"""Copy of the rows an admission found missing into another layer's GPU buffer.

Wire string ``"host_row_cache_copy"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/host_row_cache_copy.rs``.

A layer that reuses an earlier layer's selection has the same positions in the
same slots, but its own rows. This launch reads the (source, slot) list that
``host_row_cache_admit`` wrote and copies this layer's rows from pinned host
memory. It is a kind of its own because it neither looks anything up nor
depends on the selection's size, and because an engine runs it on a stream of
its own beside the layers before the one that needs it.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND: str = "host_row_cache_copy"


@dataclass(frozen=True)
class HostRowCacheCopyArgs(KernelArgs):
    requests: int = arg(unit="requests", doc="Requests whose missing rows are in the list.")
    missing_rows: int = arg(
        unit="rows", doc="Rows copied, over all requests, spread evenly over them."
    )
    row_bytes: int = arg(unit="bytes", doc="One position's cache row in one layer.")


DOC = KernelDoc(
    title="Host row cache copy",
    summary="Copies an admission's missing rows from host memory into another layer's buffer.",
    description=(
        "Reads the (source, slot) list of the rows that host_row_cache_admit found missing and "
        "copies the same positions' rows of another layer from pinned host memory to the same "
        "slots of that layer's buffer. 16 CTAs are launched and one per 700 rows works, so that a "
        "small copy leaves the other SMs to the kernels it runs beside."
    ),
    category="Attention",
    subcategory="DSA",
    formula=("bytes = missing_rows·(2·row_bytes + 8)", "GB/s = bytes / time"),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} The list comes from one admission over the same inputs as "
        "host_row_cache_admit. Before timing, one copy into a cleared buffer is checked byte for "
        "byte against host memory."
    ),
    caveats=(
        "The kernel runs alone on the GPU and on its PCIe link. An engine runs it beside other "
        "kernels, and how much each slows the other is not in the time.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cuda_shared_tile",
        # As host_row_cache_admit.
        supports=BackendSupport(compute=None, sm_targets=frozenset({"sm_100f"})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.host_row_cache",
            function_name="profile_host_row_cache_copy",
        ),
        table_name=KIND,
        args_schema=HostRowCacheCopyArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "Our CUDA kernel (host_row_cache_vendor): up to 16 CTAs of 512 threads, 256-bit "
                "loads for 576-byte rows and 128-bit loads for 656-byte rows; up to 32 requests."
            ),
        ),
    )
)
