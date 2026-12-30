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
        raise ProgramError(f"the all-reduce needs {num_gpus} ranks, this group has {size}")
    return group


@register
class MnnvlAllReduce(Adapter):
    kind, backend = "all_reduce_fusion", "flashinfer_mnnvl"
    collective = True
    supplies = ("the MNNVL workspace (vLLM's byte budget for this TP, shared by all layers)",)
    notes = (
        "the registered row is the mean of CUDA graph replays on the slowest rank; "
        "this is the CUPTI time of one launch, waiting for the other ranks included",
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
                raise ProgramError("FlashInfer's MNNVL multicast is not available")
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
    notes = ("sums in place, the output is the input's storage; the IR records a new tensor",)

    def check_call(self, call, operands, batch):
        (slot,) = call.slots
        ((args),) = slot.launches
        source = operands["input"]
        check_shapes(dict.fromkeys(("input", "output"), (source.shape, source.dtype)), operands)
        size = math.prod(source.shape) * DType.from_value(source.dtype).size_bytes()
        if size != args["message_size_bytes"]:
            raise ProgramError(f"message: {args['message_size_bytes']} bytes, input: {size} bytes")

    def prepare(self, torch, args):
        import torch.distributed as dist

        _group(args["num_gpus"])

        def run(inputs, segment):
            tensor = inputs["input"].tensor
            segment("", lambda: dist.all_reduce(tensor))
            return {"output": Value(tensor)}

        return Launch(run)
