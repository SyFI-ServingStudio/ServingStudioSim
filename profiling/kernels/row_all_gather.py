"""Variable-shard all-gather of bf16 rows within a GPU group."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND = "row_all_gather"


@dataclass(frozen=True)
class RowAllGatherArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the group.")
    per_rank_tokens: tuple[int, ...] = arg(
        unit="tokens", doc="Rows each GPU contributes, in rank order."
    )
    hidden_size: int = arg(unit="elements", doc="Elements in each row.")
    dtype: DType = arg(doc="Element type of the rows; bf16 is measured.")
    fabric: str = arg(doc="Interconnect label; these backends require nvlink.")


DOC = KernelDoc(
    title="Row all-gather",
    summary="Every GPU of a group receives every GPU's rows.",
    description=(
        "GPU r contributes per_rank_tokens[r] rows of hidden_size elements and every GPU "
        "receives all sum(per_rank_tokens) rows in rank order (all-gatherv semantics). A "
        "data-parallel group that runs one op sharded over its members (for example a "
        "tensor-parallel attention block inside data-parallel attention) gathers its "
        "members' inputs this way before the op."
    ),
    category="Communication",
    formula=(
        "row bytes = hidden_size · 2 (bf16)",
        "received bytes = max over GPUs of (sum(per_rank_tokens) − own rows) · row bytes",
        "algbw = busbw = max(received bytes, sent bytes) / time",
    ),
    default_metric="time_ms",
    method=(
        "N calls captured in one CUDA graph and replayed back to back; CUDA-event time per "
        "call on each GPU, the slowest GPU kept. Every shape is first checked bit for bit "
        "against a Torch concatenation of the GPUs' rows."
    ),
    caveats=(
        "Each group is measured alone on num_gpus GPUs; in serving, the other groups of the "
        "node run their gathers at the same time.",
        "FlashInfer does not list B300 for MixedComm (flashinfer_mixed_comm_*). Its kernels compile "
        "for sm_103a, and the derived image vllm_mixed_comm_env adds that GPU to the Python check. "
        "On B300 the runner's comparison with Torch is the evidence that the output is right.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="mnnvl_lamport",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.moe_ep_mnnvl_lamport",
            function_name="profile_row_all_gather_batch",
        ),
        table_name=KIND,
        args_schema=RowAllGatherArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        imex_channel=True,
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "One kernel launch: every GPU stores its rows directly into every peer's landing "
                "rows in fabric (MNNVL) memory; each GPU copies the arrived rows out "
                "(Lamport-style arrival, one round marker per peer, no separate barrier)."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/comm/moe_alltoall_lamport.cuh",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="mnnvl_pull",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.moe_ep_mnnvl_lamport",
            function_name="profile_row_all_gather_pull_batch",
        ),
        table_name=KIND,
        args_schema=RowAllGatherArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        imex_channel=True,
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "One kernel launch, reader side only: every GPU's rows already sit in its own "
                "fabric-mapped buffer (the producer wrote them there); after a ready flag per "
                "peer, each GPU reads every row from its owner. The producer's write into the "
                "mapped buffer is not part of this time."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/comm/moe_alltoall_lamport.cuh",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_pynccl",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.moe_ep_collectives_vllm_pynccl",
            function_name="profile_row_all_gather_batch",
        ),
        table_name=KIND,
        args_schema=RowAllGatherArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "vLLM's TP all-gather of bf16 rows through PyNcclCommunicator: one NCCL "
                "AllGather (all_gatherv when the shards differ), the sequence-parallel "
                "gather before attention."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/pynccl.py",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_mixed_comm_multicast",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_90a", "sm_100a", "sm_103a"})
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.flashinfer_direct_exchange",
            function_name="profile_row_all_gather_multicast_batch",
        ),
        table_name=KIND,
        args_schema=RowAllGatherArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_mixed_comm_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "FlashInfer MixedComm all-gather, mode FUSED_OPT_WAITS_MC: every GPU stores its "
                "rows once through an NVLink multicast mapping of all peers' buffers. A pair of "
                "bf16 -0.0 arrives as +0.0, so rows that are not bf16 numbers can be altered. "
                "Equal shards on 2, 4 or 8 GPUs of one node only. FlashInfer 0.7.6.post1."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/comm/mixed_comm.cuh",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_mixed_comm_unicast",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_90a", "sm_100a", "sm_103a"})
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.flashinfer_direct_exchange",
            function_name="profile_row_all_gather_unicast_batch",
        ),
        table_name=KIND,
        args_schema=RowAllGatherArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_mixed_comm_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "FlashInfer MixedComm all-gather, mode FUSED_OPT_WAITS_UC: every GPU stores its "
                "rows to each peer's buffer in turn. A pair of bf16 -0.0 arrives as +0.0, so rows "
                "that are not bf16 numbers can be altered. "
                "Equal shards on 2, 4 or 8 GPUs of one node only. FlashInfer 0.7.6.post1."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/comm/mixed_comm.cuh",
        ),
    )
)
