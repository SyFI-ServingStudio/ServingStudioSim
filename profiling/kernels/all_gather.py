"""All-gather collective kernel kind.

All Python-side per-kernel knowledge for ``all_gather`` lives here: the wire
string ``KIND``, the ``AllGatherArgs`` schema, and the ``register(...)`` call
that wires the ``nccl`` backend into ``profiling.db.registry``.

Wire string: ``"all_gather"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/engine/src/timing/kernels/all_gather.rs`` and the facade stem that
generates ``get_all_gather_times`` / ``count_missing_all_gather``.

Training uses it for FSDP parameter all-gathers and context-parallel activation
gathers (``dist.all_gather_into_tensor``). Like ``all_reduce``: ``metric_family=COMM``,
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

KIND: str = "all_gather"


@dataclass(frozen=True)
class AllGatherArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the group, one rank each.")
    # FULL gathered buffer every rank ends up with; each rank contributes
    # message_size_bytes / num_gpus.
    message_size_bytes: int = arg(
        unit="bytes",
        doc="Full gathered buffer each GPU receives; each GPU contributes 1/num_gpus of it.",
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
    title="All-gather",
    summary="Every GPU of a group receives the concatenation of every GPU's shard.",
    description=(
        "FSDP gathers a module's sharded parameters before using them, and context "
        "parallelism gathers each GPU's slice of an activation (for example the latent "
        "KV) into the full sequence. message_size_bytes is the full gathered buffer; each "
        "GPU contributes message_size_bytes / num_gpus. Measured on the GPUs of one node."
    ),
    category="Communication",
    formula=(
        "algbw = message_size_bytes / time",
        "busbw = algbw · (N − 1) / N, for N = num_gpus",
    ),
    default_metric="busbw_gbps",
    caveats=(
        "busbw is the number to compare with the link: it scales algbw by the "
        "(N − 1) / N of the buffer each GPU receives from the others.",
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
            module_name="profiling.runners.comm.nccl", function_name="profile_all_gather_batch"
        ),
        table_name=KIND,
        args_schema=AllGatherArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary="torch.distributed.all_gather_into_tensor on the NCCL backend.",
            url="https://github.com/NVIDIA/nccl",
        ),
    )
)
