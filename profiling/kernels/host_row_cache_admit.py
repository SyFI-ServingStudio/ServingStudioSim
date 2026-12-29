"""Admission of selected cache rows from pinned host memory into a per-request GPU buffer.

Wire string ``"host_row_cache_admit"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/host_row_cache_admit.rs``.

Sparse attention whose KV rows live in host memory keeps a fixed number of rows
per request and layer on the GPU. After a layer has selected its top-k
positions, this one launch finds which are absent, gives each a slot, reads its
row over PCIe and writes, for every selection, the slot the attention reads.
Layers that reuse the selection only repeat the copy: ``host_row_cache_copy``.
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

KIND: str = "host_row_cache_admit"


@dataclass(frozen=True)
class HostRowCacheAdmitArgs(KernelArgs):
    requests: int = arg(unit="requests", doc="Requests in the launch, each with its own buffer.")
    missing_rows: int = arg(
        unit="rows", doc="Distinct selected rows not on the GPU, over all requests, spread evenly."
    )
    query_rows: int = arg(
        unit="rows", doc="Query rows per request (verified tokens), each with its own selection."
    )
    top_k: int = arg(unit="rows", doc="Positions one query row selects.")
    row_bytes: int = arg(unit="bytes", doc="One position's cache row in one layer.")


DOC = KernelDoc(
    title="Host row cache admission",
    summary="Finds the selected cache rows missing from the GPU buffer and loads them over PCIe.",
    description=(
        "Every request keeps a buffer of cache rows on the GPU; all its rows are in pinned host "
        "memory. A cluster of 8 CTAs per request looks its selections up in a position-to-slot "
        "map, claims each missing position once, takes slots from a ring that skips the rows this "
        "step selected, and loads the missing rows while the slots are being chosen. It writes "
        "the slot of every selection and the (source, slot) list of the missing rows."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "bytes = 2·missing_rows·row_bytes + 8·requests·query_rows·top_k",
        "GB/s = bytes / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Only the admission kernel is counted; device copies put the buffer's "
        "state back after each launch, so that every launch misses the same rows. Each request "
        "has 100,000 positions, 65,536 of them on the GPU, and its query rows share 80% of their "
        "selections. Host rows are random bytes on the GPU's NUMA node. One launch is checked "
        "before timing: miss counts, slots, and the bytes of every missing row."
    ),
    caveats=(
        "The buffer's size is not a field: 32,768 and 65,536 rows per request measured the same "
        "at every one of 30 shapes on B200.",
        "The misses are even over the requests. With 1,660 of 2,400 missing rows in one of 16 "
        "requests the launch took 54 us instead of 40.",
        "The kernel runs alone on the GPU and on its PCIe link.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cuda_cluster_ring",
        # Byte rows: no dtype. Built for sm_100; thread block clusters and bulk
        # copies out of host memory exist from SM90, but it was only checked on SM10x.
        supports=BackendSupport(compute=None, sm_targets=frozenset({"sm_100f"})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.host_row_cache",
            function_name="profile_host_row_cache_admit",
        ),
        table_name=KIND,
        args_schema=HostRowCacheAdmitArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # Needs nvcc: the vendored CUDA source is built on first use.
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "Our CUDA kernel (host_row_cache_vendor): one launch, an 8-CTA cluster per "
                "request, ring replacement. Built for top-k 2048, 1 or 8 query rows and rows of "
                "576 or 656 bytes; up to 32 requests."
            ),
        ),
    )
)
