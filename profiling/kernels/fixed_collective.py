"""Equal-count byte collectives over one node's group of GPUs."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import KernelArgs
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
        "All output bytes are first checked against independently generated source blocks. "
        + COLLECTIVE_METHOD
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

# The same NCCL call from SGLang's process group, in SGLang's image.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_nccl",
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.sglang_nccl",
            function_name="profile_all_gather_batch",
        ),
        table_name=KIND,
        args_schema=FixedCollectiveArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        row_provenance_ref=RunnerRef(
            module_name="profiling.runners.comm._nccl_transport",
            function_name="row_provenance",
        ),
        doc=BackendDoc(
            summary=(
                "GroupCoordinator.all_gather_into_tensor of an SGLang tensor-parallel group, "
                "all_gather only. NCCL's own log shows the transport of every connection, and "
                "a batch has rows only if all of them match: fabric pcie_p2p is P2P between "
                "the GPUs without NVLink, pcie is SHM through host memory, nvlink is P2P over "
                "NVLink. The row's version note has the connections."
            ),
            url=(
                "https://github.com/sgl-project/sglang/blob/"
                "9d547e19ff519f0d1b964b0b1c014d98dc65caf4/python/sglang/srt/distributed/"
                "parallel_state.py"
            ),
        ),
    )
)
