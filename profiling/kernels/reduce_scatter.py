"""Reduce-scatter collective kernel kind.

All Python-side per-kernel knowledge for ``reduce_scatter`` lives here: the wire
string ``KIND``, the ``ReduceScatterArgs`` schema, and the ``register(...)`` call
that wires the ``nccl`` backend into ``profiling.db.registry``.

Wire string: ``"reduce_scatter"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/engine/src/timing/kernels/reduce_scatter.rs`` and the facade stem that
generates ``get_reduce_scatter_times`` / ``count_missing_reduce_scatter``.

Training uses it for FSDP gradient reduce-scatters and context-parallel activation
gradients (``dist.reduce_scatter_tensor`` with sum). Like ``all_reduce``: ``metric_family=COMM``,
``gpu_count_fn`` reserves ``num_gpus`` real GPUs, and the runner is referenced
lazily so the main process never imports torch.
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

KIND: str = "reduce_scatter"


@dataclass(frozen=True)
class ReduceScatterArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the group, one rank each.")
    # FULL buffer every rank hands in; each rank gets back the summed
    # message_size_bytes / num_gpus slice.
    message_size_bytes: int = arg(
        unit="bytes",
        doc="Full buffer each GPU contributes; each GPU receives 1/num_gpus of the sum.",
    )
    dtype: DType = arg(doc="Element type of the buffer. The simulator profiles bf16 only.")
    # Row/cache key only, as in all_reduce: the run uses whatever links the
    # reserved GPUs have.
    fabric: str = arg(
        doc=(
            "Interconnect label, such as nvlink. It keys the row; the run uses "
            "whatever links the reserved GPUs have."
        )
    )


DOC = KernelDoc(
    title="Reduce-scatter",
    summary="Sum one buffer across a group; each GPU keeps its own 1/N slice of the sum.",
    description=(
        "FSDP reduce-scatters a module's full gradients into each GPU's shard, and context "
        "parallelism sums the full-sequence gradient of a gathered activation (for example "
        "the latent KV) back to each GPU's slice. message_size_bytes is the full buffer each "
        "GPU contributes; each receives message_size_bytes / num_gpus. Measured on the GPUs "
        "of one node."
    ),
    category="Communication",
    formula=(
        "algbw = message_size_bytes / time",
        "busbw = algbw · (N − 1) / N, for N = num_gpus",
    ),
    default_metric="busbw_gbps",
    caveats=(
        "busbw is the number to compare with the link: it scales algbw by the "
        "(N − 1) / N of the buffer each GPU sends to the others.",
        "Cost is keyed by bytes, not dtype: rows are measured at bf16.",
    ),
    method=(
        "Wall time between two CUDA events around repeated calls, as all_reduce: each "
        "size runs 50 warm-up calls, a barrier, then 100 timed calls back to back in the "
        "same live process group; the time is rank 0's mean per call. Energy is not "
        "measured for collectives."
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="nccl",
        # Comm is size-keyed — dtype-agnostic.
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.nccl", function_name="profile_reduce_scatter_batch"
        ),
        table_name=KIND,
        args_schema=ReduceScatterArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary="torch.distributed.reduce_scatter_tensor with sum, on the NCCL backend.",
            url="https://github.com/NVIDIA/nccl",
        ),
    )
)
