"""CuTe DSL SM100 fused GEMM + reduce-scatter kernel kind (vLLM).

Wraps vLLM's ``Sm100GemmRsAr`` / ``GemmRsAr`` (``all_reduce=False``), which
computes a row-parallel BF16 GEMM ``[m, k] @ [n, k]^T`` on each TP rank and
fuses the cross-rank NVLink-multicast reduce-scatter into the epilogue,
writing ``[cdiv(m, num_gpus), n]`` locally on each rank.
"""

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
from profiling.db.work import KernelWork
from profiling.runners.comm._multinode import local_rank_count

KIND: str = "cute_gemm_rs"


@dataclass(frozen=True)
class CuteGemmRsArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the tensor-parallel group.")
    m: int = arg(
        unit="tokens",
        doc="Total token rows entering the row-parallel projection on each rank.",
    )
    n: int = arg(unit="elements", doc="Output width (hidden dimension) of the projection.")
    k: int = arg(
        unit="elements",
        doc="Reduction width (per-rank input dimension) of the row-parallel projection.",
    )
    dtype: DType = arg(doc="Element type of activations, weights, and output.")
    fabric: str = arg(
        doc=(
            "Interconnect label used to identify the measurement; the run uses the "
            "reserved GPUs' NVLink multicast domain."
        )
    )


DOC = KernelDoc(
    title="Fused GEMM + reduce-scatter (CuTe DSL)",
    summary=(
        "Row-parallel GEMM fused with NVLink-multicast reduce-scatter across a "
        "tensor-parallel group."
    ),
    description=(
        "Computes each rank's partial [m, k] @ [n, k]^T product and sums the "
        "partials across ranks in FP32 via SM100 NVLink multicast reductions "
        "(multimem.ld_reduce) inside the same CuTe DSL kernel, writing each "
        "rank's [cdiv(m, num_gpus), n] output shard directly to local memory."
    ),
    category="Communication",
    formula=(
        "output_r = (Σ_p x_p @ w_p^T)[r·local_m : (r+1)·local_m], local_m = ceil(m / num_gpus)",
        "algbw = padded_m·n·bytes per element / time",
        "busbw = algbw · (num_gpus − 1) / num_gpus",
    ),
    default_metric="time_ms",
    method=(
        "vLLM's GemmRsAr.apply (all_reduce=False) over a symmetric-memory "
        "multicast workspace. Each shape is checked against an FP32 PyTorch "
        "matmul + reduce-scatter reference, then timed with synchronized "
        "per-rank CUPTI captures (L2 cleared and ranks barrier-aligned before "
        "each launch), keeping the median across launches of the slowest rank."
    ),
    caveats=(
        "Requires SM100-family GPUs with NVLink multicast (fabric='nvlink'), "
        "num_gpus in {2, 4, 8, 16}, n divisible by 128, and k divisible by 64 "
        "for BF16.",
    ),
    reference=None,
    fuses_communication=True,
)


def work(args: CuteGemmRsArgs) -> KernelWork:
    """The local partial GEMM's FLOPs and HBM bytes (activations and weight
    read once, this GPU's output shard written once); the row's bus bandwidth
    already gives the network bytes."""

    itemsize = args.dtype.size_bytes()
    local_m = -(-args.m // args.num_gpus)
    return KernelWork(
        flops=2.0 * args.m * args.n * args.k,
        hbm_bytes=float((args.m * args.k + args.n * args.k + local_m * args.n) * itemsize),
    )


# Source evidence for BackendSupport:
# vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py (`maybe_init_gemm_rs_ar`):
# requires `current_platform.is_device_capability_family(100)` (SM100-family,
# tcgen05 + multimem.ld_reduce) and BF16 model dtype.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cutedsl",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.cute_gemm_rs",
            function_name="profile_cute_gemm_rs_batch",
        ),
        table_name=KIND,
        args_schema=CuteGemmRsArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        imex_channel=True,
        gpu_count_fn=lambda spec: local_rank_count(
            int(spec["num_gpus"]), str(spec.get("fabric", "nvlink"))
        ),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "vLLM's SM100 CuTe DSL Sm100GemmRsAr kernel (all_reduce=False) "
                "fusing a BF16 row-parallel GEMM with NVLink-multicast reduce-scatter."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py",
        ),
    )
)
