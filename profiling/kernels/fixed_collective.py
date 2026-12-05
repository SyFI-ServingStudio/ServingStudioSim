"""Equal-count byte collectives over a single NVLink group."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import BackendSupport, KernelProfilerSpec, MetricFamily, RunnerRef, register

KIND = "fixed_collective"


@dataclass(frozen=True)
class FixedCollectiveArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="Number of ranks participating in the collective.")
    operation: str = arg(doc="all_to_all, all_gather, or broadcast (root 0).")
    bytes_per_peer: int = arg(unit="bytes", doc="One source-to-destination block, in bytes.")
    fabric: str = arg(doc="Interconnect used by the group.")


DOC = KernelDoc(
    title="Fixed-count byte collective",
    summary="Exchange equal contiguous byte blocks across the group.",
    description=(
        "All-to-all transposes one distinct block for each rank pair. All-gather "
        "replicates each source's block on all ranks. Broadcast replicates the root's block."
    ),
    category="Communication",
    formula=(
        "busbw = (num_gpus − 1) × bytes_per_peer / time for an exchange",
        "busbw = bytes_per_peer / time for a broadcast",
    ),
    method=(
        "Check all output bytes against independently generated source blocks. Capture one "
        "NCCL operation in a CUDA graph. Each replay displaces at least 256 MiB from L2 "
        "before the start event. Take the median of the slowest-rank time per replay."
    ),
    default_metric="time_ms",
    caveats=("All ranks send the same block size. Padding contributes to the payload.",),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="nccl",
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.fixed_collective",
            function_name="profile_fixed_collective_batch",
        ),
        table_name=KIND,
        args_schema=FixedCollectiveArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(summary="PyTorch distributed byte collectives over NCCL."),
    )
)
