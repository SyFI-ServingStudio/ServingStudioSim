"""One-root sum-reduce collective kernel kind.

Wire string ``"nccl_reduce"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/engine/src/timing/kernels/nccl_reduce.rs`` and the facade stem
``get_nccl_reduce_times`` / ``count_missing_nccl_reduce``.

Every GPU of the ``num_gpus`` group holds a ``message_size_bytes`` buffer and
rank 0 receives their elementwise sum (``torch.distributed.reduce`` with
``ReduceOp.SUM`` over NCCL, default algorithm selection). The mirror of
``nccl_broadcast``: used where peers hand partial sums back to one owner, e.g.
a KDA tensor-parallel group returning a single owner's chunk output.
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

KIND: str = "nccl_reduce"


@dataclass(frozen=True)
class NcclReduceArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the group, one rank each; rank 0 is the root.")
    message_size_bytes: int = arg(
        unit="bytes", doc="Every GPU's buffer; rank 0 receives the elementwise sum of all of them."
    )
    dtype: DType = arg(
        doc="Element type of the buffer and the sum. The simulator profiles bf16 only."
    )
    # Network fabric token (Rust `Fabric` serde wire form, e.g. "nvlink"). A
    # row/cache key only — the runner body does not use it.
    fabric: str = arg(
        doc=(
            "Interconnect label, such as nvlink. It keys the row; the run uses "
            "whatever links the reserved GPUs have."
        )
    )


DOC = KernelDoc(
    title="Reduce",
    summary="Every GPU of a group sends its buffer; one GPU receives the sum.",
    description=(
        "Every rank holds message_size_bytes; rank 0 receives their elementwise sum "
        "through torch.distributed.reduce (ReduceOp.SUM) on NCCL, letting NCCL choose "
        "the algorithm (a pipelined ring on one NVLink node; NVLS has no reduce). A "
        "tensor-parallel group uses it to return one owner's partial outputs summed."
    ),
    category="Communication",
    formula=(
        "algbw = message_size_bytes / time",
        "busbw = algbw (each GPU sends the buffer once)",
    ),
    default_metric="busbw_gbps",
    caveats=(
        "Cost is keyed by bytes, not dtype: rows are measured at bf16 with a bf16 sum.",
        "The fabric label keys the result but does not select links.",
    ),
    method=(
        "Every size is first checked: rank 0 must hold the exact sum of small "
        "integer-valued buffers (exact in bf16). Then 20 eager warm-up calls, 4 to 100 "
        "calls captured in one CUDA graph and replayed 20 times back to back; CUDA-event "
        "time per call on each GPU, the slowest GPU kept. Replay keeps host launch cost "
        "out of small sizes. Energy is not measured for collectives."
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="nccl",
        # Comm is size-keyed (an fp8 payload is fewer bytes on the bf16 curve).
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.nccl",
            function_name="profile_nccl_reduce_batch",
        ),
        table_name=KIND,
        args_schema=NcclReduceArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary="torch.distributed.reduce (sum) to rank 0 on the NCCL backend.",
            url="https://github.com/NVIDIA/nccl",
        ),
    )
)
