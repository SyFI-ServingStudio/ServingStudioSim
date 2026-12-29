"""Fused all-gather + GEMM kernel kind (PyTorch symmetric memory / vLLM).

Wraps ``torch.ops.symm_mem.fused_all_gather_matmul(..., return_A=False)``,
which all-gathers sharded
BF16 activations ``[m / num_gpus, k]`` across a tensor-parallel group and
multiplies them by a column-parallel weight ``[n, k]^T`` to produce ``[m, n]``
while overlapping communication and compute (or running a multimem all-gather +
single GEMM for ``m <= 2048``).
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

KIND: str = "fused_ag_gemm"


@dataclass(frozen=True)
class FusedAgGemmArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the tensor-parallel group.")
    m: int = arg(
        unit="tokens",
        doc="Total gathered token rows (each rank contributes m / num_gpus rows).",
    )
    n: int = arg(
        unit="elements",
        doc="Per-rank output width of the column-parallel projection.",
    )
    k: int = arg(
        unit="elements",
        doc="Hidden width (input / reduction dimension) of the gathered activations.",
    )
    dtype: DType = arg(doc="Element type of activations, weights, and output.")
    fabric: str = arg(
        doc=(
            "Interconnect label used to identify the measurement; the run uses the "
            "reserved GPUs' symmetric-memory NVLink domain."
        )
    )


DOC = KernelDoc(
    title="Fused all-gather + GEMM (symmetric memory)",
    summary=(
        "All-gather sharded activations across a tensor-parallel group fused "
        "with a column-parallel GEMM via torch.ops.symm_mem.fused_all_gather_matmul."
    ),
    description=(
        "Collects [m / num_gpus, k] BF16 activation shards from every TP rank "
        "into [m, k] and computes the column-parallel projection [m, k] @ [n, k]^T "
        "as one fused symmetric-memory call (return_A=False). Up to 2048 total "
        "rows on multicast-capable GPUs, PyTorch runs a multimem all-gather into "
        "the workspace followed by one GEMM; above 2048 rows it overlaps copy-engine "
        "all-gather chunks with chunked GEMMs between symmetric-memory barriers."
    ),
    category="Communication",
    formula=(
        "output_r = all_gather(x)[0:m] @ w_r^T, x_r: [m / num_gpus, k], w_r: [n, k]",
        "algbw = m·k·bytes per element / time",
        "busbw = algbw · (num_gpus − 1) / num_gpus",
    ),
    default_metric="time_ms",
    method=(
        "torch.ops.symm_mem.fused_all_gather_matmul(..., return_A=False) over "
        "a pre-reserved torch symmetric-memory workspace. Each shape is verified "
        "against an FP32 PyTorch all-gather + matmul reference, then timed as one "
        "synchronized unit with CUPTI (including memcpy records and interval-union "
        "across overlapping streams, L2 cleared and ranks barrier-aligned before "
        "each launch), keeping the median across launches of the slowest rank."
    ),
    caveats=(
        "Requires CUDA symmetric-memory NVLink fabric (fabric='nvlink'), BF16 "
        "tensors, num_gpus >= 2, and m divisible by num_gpus.",
        "TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP is left unset: torch then never takes "
        "its native path.",
        "vLLM v0.36.0's sp_all_gather_matmul keeps the gathered input (return_A=True), "
        "which adds one copy to what is measured here.",
    ),
    reference=None,
    fuses_communication=True,
)


def work(args: FusedAgGemmArgs) -> KernelWork:
    """The local GEMM's FLOPs and HBM bytes (gathered activations, weight and
    output once each); the row's bus bandwidth already gives the network bytes."""

    itemsize = args.dtype.size_bytes()
    return KernelWork(
        flops=2.0 * args.m * args.n * args.k,
        hbm_bytes=float((args.m * args.k + args.n * args.k + args.m * args.n) * itemsize),
    )


# Source evidence for BackendSupport:
# torch/distributed/_symmetric_memory/__init__.py (`_fused_all_gather_matmul`):
# requires CUDA with torch symmetric memory and BF16 dtype.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_symm_mem",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.fused_ag_gemm",
            function_name="profile_fused_ag_gemm_batch",
        ),
        table_name=KIND,
        args_schema=FusedAgGemmArgs,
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
                "torch.ops.symm_mem.fused_all_gather_matmul in the vLLM image "
                "(return_A=False) over a reserved symmetric-memory workspace."
            ),
            url="https://github.com/pytorch/pytorch/blob/main/torch/distributed/_symmetric_memory/__init__.py",
        ),
    )
)
