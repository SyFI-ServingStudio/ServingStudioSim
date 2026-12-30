"""Variable-shard reduce-scatter used to combine naive DP/EP MoE outputs."""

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
from profiling.kernels._collective import COLLECTIVE_METHOD
from profiling.runners.comm._multinode import local_rank_count

KIND = "moe_ep_reduce_scatter"


@dataclass(frozen=True)
class MoeEpReduceScatterArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the data-parallel group.")
    per_rank_tokens: tuple[int, ...] = arg(
        unit="tokens", doc="Output token counts for each GPU, in rank order."
    )
    hidden_size: int = arg(unit="elements", doc="Elements in each token's hidden state.")
    dtype: DType = arg(doc="Element type of the hidden states; bf16 is measured.")
    fabric: str = arg(
        doc="Interconnect: nvlink (one node), or infiniband (vllm_pynccl over the job's nodes)."
    )


DOC = KernelDoc(
    title="MoE output reduce-scatter",
    summary="Sum expert outputs across GPUs and return each GPU's token shard.",
    description=(
        "Under vLLM's default all-to-all backend, allgather_reducescatter, a MoE "
        "layer with data and expert parallelism ends with a reduce-scatter. Every "
        "GPU holds its experts' partial outputs for all gathered tokens, and GPU r "
        "gets back the sum for its own per_rank_tokens[r] tokens. Equal shards use "
        "reduce_scatter, unequal shards reduce_scatterv."
    ),
    category="Communication",
    formula=(
        "largest shard bytes = max(per_rank_tokens) · hidden_size · 2",
        "algbw = largest shard bytes / time",
        "busbw = (num_gpus − 1) · largest shard bytes / time",
    ),
    default_metric="time_ms",
    method=("Input tensors are built before timing. " + COLLECTIVE_METHOD),
    caveats=(
        "vllm_pynccl follows the NCCL build: 2.32.3 (vLLM v0.36.0) picks its LL128 protocol at "
        "4 to 12.6 MB on 8 B200, where 2.29.7 picked SIMPLE.",
        "Measured with NCCL_NVLS_ENABLE=0: NVLS multicast is unavailable on the profiling host.",
        "The reported bandwidth uses the largest output shard, rather than "
        "the total input tensor size.",
        "FlashInfer does not list B300 for MixedComm (flashinfer_mixed_comm_*). Its kernels "
        "compile for sm_103a, and the derived image vllm_mixed_comm_env adds that GPU to the "
        "Python check. On B300 the runner's comparison with Torch is the evidence that the output "
        "is right.",
    ),
    # The runner checks against a Torch sum but has no separate reference module.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_pynccl",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.moe_ep_collectives_vllm_pynccl",
            function_name="profile_moe_ep_reduce_scatter_batch",
        ),
        table_name=KIND,
        args_schema=MoeEpReduceScatterArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        # NCCL cannot bind NVLS multicast memory on the B200 host (CUDA error
        # 401 at communicator setup, NCCL 2.29.7; logs/20261003_4_dp_attn_ep/
        # debug/3416.out), and the collective then fails as "unhandled cuda
        # error". With NVLS off NCCL runs its NVLink ring/tree algorithms.
        # all_gatherv is grouped broadcasts, which never use NVLS anyway.
        worker_env=(("NCCL_NVLS_ENABLE", "0"),),
        # Over InfiniBand the group spans the job's nodes: L1b reserves this
        # node's share and the other nodes' peer agents run the rest
        # (`profiling.runners.comm._multinode`).
        gpu_count_fn=lambda spec: local_rank_count(
            int(spec["num_gpus"]), str(spec.get("fabric", "nvlink"))
        ),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "vLLM's PyNCCL wrapper: reduce_scatter, or reduce_scatterv for unequal shards."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/pynccl.py",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="mnnvl_lamport",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.moe_ep_mnnvl_lamport",
            function_name="profile_moe_ep_reduce_scatter_batch",
        ),
        table_name=KIND,
        args_schema=MoeEpReduceScatterArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        imex_channel=True,
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "One kernel launch: every GPU stores each owner's partial rows directly into the "
                "owner's landing rows in fabric (MNNVL) memory; the owner sums the arrived rows in"
                " fp32 in rank order (Lamport-style arrival, no separate barrier)."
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
            function_name="profile_moe_ep_reduce_scatter_pull_batch",
        ),
        table_name=KIND,
        args_schema=MoeEpReduceScatterArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        imex_channel=True,
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "One kernel launch, reader side only: every GPU's partials already sit in its own "
                "fabric-mapped buffer (the expert kernel wrote them there); after a ready flag per"
                " peer, the owner reads its rows from every GPU and sums them in fp32 in rank "
                "order. The producer's write into the mapped buffer is not part of this time."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/comm/moe_alltoall_lamport.cuh",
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
            function_name="profile_reduce_scatter_multicast_batch",
        ),
        table_name=KIND,
        args_schema=MoeEpReduceScatterArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_mixed_comm_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "FlashInfer MixedComm reduce-scatter, mode FUSED_OPT_WAITS_MC: every GPU keeps its "
                "partials in its own buffer and the owner reads their fp32 sum with NVLink "
                "multicast reduction loads. Sums that are bf16 numbers are exact; others can be "
                "one bf16 step off the rounded fp32 sum. "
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
            function_name="profile_reduce_scatter_unicast_batch",
        ),
        table_name=KIND,
        args_schema=MoeEpReduceScatterArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_mixed_comm_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "FlashInfer MixedComm reduce-scatter, mode FUSED_OPT_WAITS_UC: every GPU stores "
                "each owner's partials into the owner's buffer; the owner sums them in fp32, its "
                "own first and then its peers in ring order. "
                "Equal shards on 2, 4 or 8 GPUs of one node only. FlashInfer 0.7.6.post1."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/comm/mixed_comm.cuh",
        ),
    )
)
