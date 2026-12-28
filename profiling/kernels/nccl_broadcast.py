"""One-root broadcast collective kernel kind.

Wire string ``"nccl_broadcast"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/engine/src/timing/kernels/nccl_broadcast.rs`` and the facade stem
``get_nccl_broadcast_times`` / ``count_missing_nccl_broadcast``.

Rank 0 holds ``message_size_bytes`` and every other GPU of the ``num_gpus``
group receives a copy (``torch.distributed.broadcast`` over NCCL, default
algorithm selection). Used where one owner hands a whole buffer to its peers,
e.g. a context-parallel group's chunk owner broadcasting a request's prefix KV.
Mirrors ``all_reduce``: comm metric family, list-native runner, size-keyed.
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

KIND: str = "nccl_broadcast"


@dataclass(frozen=True)
class NcclBroadcastArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the group, one rank each; rank 0 is the root.")
    message_size_bytes: int = arg(
        unit="bytes", doc="Whole buffer the root sends; every other GPU receives all of it."
    )
    dtype: DType = arg(doc="Element type of the buffer. The simulator profiles bf16 only.")
    # Network fabric token (Rust `Fabric` serde wire form, e.g. "nvlink"). A
    # row/cache key only — the runner body does not use it.
    fabric: str = arg(
        doc=(
            "Interconnect label, such as nvlink. It keys the row; the run uses "
            "whatever links the reserved GPUs have."
        )
    )


DOC = KernelDoc(
    title="Broadcast",
    summary="One GPU sends a whole buffer to every other GPU of its group.",
    description=(
        "Rank 0 broadcasts message_size_bytes to the other num_gpus − 1 GPUs with "
        "torch.distributed.broadcast on NCCL, letting NCCL choose the algorithm "
        "(a pipelined ring on one NVLink node; NVLS has no broadcast). A "
        "context-parallel group uses it to hand a request's prefix KV from the "
        "owner to every peer."
    ),
    category="Communication",
    formula=(
        "algbw = message_size_bytes / time",
        "busbw = algbw (each GPU receives the buffer once)",
    ),
    default_metric="busbw_gbps",
    caveats=(
        "Cost is keyed by bytes, not dtype: rows are measured at bf16.",
        "The fabric label keys the result but does not select links.",
    ),
    method=(
        "Every size is first checked bit for bit: every GPU must hold the root's buffer. "
        "Then 20 eager warm-up calls, 4 to 100 calls captured in one CUDA graph and "
        "replayed 20 times back to back; CUDA-event time per call on each GPU, the "
        "slowest GPU kept. Replay keeps host launch cost out of small sizes. Energy is "
        "not measured for collectives."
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
            function_name="profile_nccl_broadcast_batch",
        ),
        table_name=KIND,
        args_schema=NcclBroadcastArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary="torch.distributed.broadcast from rank 0 on the NCCL backend.",
            url="https://github.com/NVIDIA/nccl",
        ),
    )
)
