"""All-reduce within a TP group: one process per rank; it returns once every rank gets here."""

from __future__ import annotations

import math

from profiling.db.args import DType
from profiling.program_exec import group as tp_group
from profiling.program_exec.adapters.base import Adapter, Launch, Value, check_shapes, register
from profiling.program_exec.ir import ProgramError


def _group(num_gpus):
    group = tp_group.current()
    size = 1 if group is None else group.world_size
    if size != num_gpus:
        raise ProgramError(f"all-reduce 要 {num_gpus} 个 rank，这个组有 {size} 个")
    return group


@register
class MnnvlAllReduce(Adapter):
    kind, backend = "all_reduce_fusion", "flashinfer_mnnvl"
    collective = True
    supplies = ("MNNVL 的 workspace（大小按 vLLM 对这个 TP 的字节预算，各层共用）",)
    notes = (
        "注册的行是 CUDA graph 回放的平均时间、取最慢的 rank；"
        "这里是一次发射的 CUPTI 时间，包含等其他 rank 到达",
    )

    def shapes(self, args):
        shape = (args["num_tokens"], args["hidden_dim"])
        return dict.fromkeys(("input", "output"), (shape, args["dtype"]))

    def prepare(self, torch, args):
        from profiling.runners.comm import flashinfer_mnnvl as runner

        if error := runner.spec_error(dict(args)):
            raise ProgramError(error)
        group = _group(args["num_gpus"])
        flashinfer_comm, _, _, torch_dist_backend = runner._imports()
        dtype = DType.from_value(args["dtype"])
        key = (args["hidden_dim"], dtype)
        if key not in group.workspaces:
            budget = runner.max_workspace_bytes(group.world_size)
            workspace = flashinfer_comm.create_allreduce_fusion_workspace(
                backend="mnnvl",
                world_size=group.world_size,
                rank=group.rank,
                max_token_num=budget // (args["hidden_dim"] * runner._ELEM_SIZE[dtype]),
                hidden_dim=args["hidden_dim"],
                dtype=dtype.torch(),
                comm_backend=torch_dist_backend(group=group.cpu_group),
                group=group.cpu_group,
            )
            if not getattr(workspace, "mc_ptr", 0):
                raise ProgramError("FlashInfer 的 MNNVL multicast 用不了")
            group.workspaces[key] = workspace
        workspace = group.workspaces[key]
        complete_at_end = args["num_tokens"] > runner.PDL_ADVANCE_LAUNCH_TOKENS

        def run(inputs, segment):
            output = segment(
                "",
                lambda: flashinfer_comm.allreduce_fusion(
                    input=inputs["input"].tensor,
                    workspace=workspace,
                    pattern=flashinfer_comm.AllReduceFusionPattern.kAllReduce,
                    launch_with_pdl=True,
                    trigger_completion_at_end=complete_at_end,
                    use_oneshot=None,
                ),
            )
            return {"output": Value(output)}

        return Launch(run)


@register
class NcclAllReduce(Adapter):
    kind, backend = "all_reduce", "nccl"
    collective = True
    notes = ("原地求和，输出就是输入那块存储；IR 记成新张量",)

    def check_call(self, call, operands, batch):
        (slot,) = call.slots
        ((args),) = slot.launches
        source = operands["input"]
        check_shapes(dict.fromkeys(("input", "output"), (source.shape, source.dtype)), operands)
        size = math.prod(source.shape) * DType.from_value(source.dtype).size_bytes()
        if size != args["message_size_bytes"]:
            raise ProgramError(f"消息是 {args['message_size_bytes']} 字节，输入有 {size} 字节")

    def prepare(self, torch, args):
        import torch.distributed as dist

        _group(args["num_gpus"])

        def run(inputs, segment):
            tensor = inputs["input"].tensor
            segment("", lambda: dist.all_reduce(tensor))
            return {"output": Value(tensor)}

        return Launch(run)
