"""FP8 sparse MLA read in place from paged caches, one call per attention layer.

Wire string: ``"paged_sparse_mla"``.

The kinds ``compressed_sparse_mla_decode`` and ``compressed_sparse_mla_prefill`` cover
FlashMLA calls whose prefill gathers a BF16 workspace first. This call reads the packed
FP8 pages in every phase, and the number of query rows alone picks the kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND = "paged_sparse_mla"


@dataclass(frozen=True)
class PagedSparseMlaArgs(KernelArgs):
    """One call over requests of equal geometry. Row ``i`` of a request is at position
    ``context_before + i``."""

    num_requests: int = arg(unit="requests", doc="Requests in the call.")
    rows_per_request: int = arg(
        unit="tokens",
        doc="Query rows per request: the verified or drafted tokens, or the prefill chunk.",
    )
    context_before: int = arg(
        unit="tokens", doc="Cached tokens before each request's first query row."
    )
    num_heads: int = arg(unit="heads", doc="Query heads on this GPU.")
    query_heads: int = arg(
        unit="heads",
        doc="Heads in the query tensor: num_heads, or more when the engine pads them.",
    )
    head_dim: int = arg(unit="elements", doc="Elements in each query and key head.")
    value_dim: int = arg(unit="elements", doc="Elements in each output head.")
    swa_window: int = arg(unit="tokens", doc="Longest sliding window of cached keys.")
    swa_index_capacity: int = arg(
        unit="tokens", doc="Allocated sliding-window indices per row, a multiple of 64."
    )
    swa_visibility: str = arg(
        doc=(
            "'causal': a row sees the last swa_window tokens up to itself. 'block': every "
            "row sees the last swa_window cached tokens and all rows of its request."
        )
    )
    swa_pool_tokens: int = arg(
        unit="tokens", doc="Size of the sliding-window cache, which the page split scans."
    )
    compress_ratio: int = arg(
        unit="tokens", doc="Source tokens per compressed key; 0 for a window-only layer."
    )
    extra_index_capacity: int = arg(
        unit="tokens", doc="Allocated compressed-key indices per row, a multiple of 64; 0 without."
    )
    page_size: int = arg(unit="tokens", doc="Tokens in one page of the sliding-window cache.")
    q_dtype: DType = arg(doc="Query and output element type.")
    cache_dtype: DType = arg(doc="Cache element type.")


DOC = KernelDoc(
    title="Paged sparse MLA (sliding window + compressed keys)",
    summary=(
        "Attend each query row to its sliding-window keys and its selected compressed keys, "
        "read in place from packed FP8 pages."
    ),
    description=(
        "One attention layer over two paged caches: the sliding-window cache and, in "
        "compressed layers, the compressed cache. Each row has its own index list and valid "
        "length for both. A cache row holds 448 FP8 elements, 64 BF16 rotary elements and 7 "
        "scales. The call includes the copy of the touched sliding-window pages into the "
        "smaller pages that the attention kernel reads, the attention kernel, and the merge "
        "of partial results when the rows are few enough for the split-key kernel."
    ),
    category="Attention",
    subcategory="Compressed sparse MLA",
    formula=(
        "O = softmax(q · K_selectedᵀ · head_dim^-0.5, sink) · V_selected, per query head",
        "S = Σ_rows (window keys + compressed keys); R = num_requests · rows_per_request",
        "TFLOPS = 2 · num_heads · (head_dim + value_dim) · S / time",
        "GB/s = (2 · R · num_heads · (head_dim + value_dim) + 584 · S) / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} Every launch of the call counts, and so does the fill that clears the "
        "page marks. Sampled rows are first checked against a PyTorch reference that rounds "
        "the weights, and the query when the kernel does, to FP8 as the kernel does."
    ),
    caveats=(
        "Compressed keys are spread evenly over the keys a row can see; no indexer picks them.",
        "Every request of a call has the same rows and context.",
    ),
    reference="profiling.runners.attention.paged_sparse_mla_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_flashinfer_sm120",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_120f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.paged_sparse_mla_sglang_sm120",
            function_name="profile_paged_sparse_mla_sglang_sm120",
        ),
        table_name=KIND,
        args_schema=PagedSparseMlaArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's flash_mla_with_kvcache_sm120 over FlashInfer: the split-key decode "
                "kernel and its merge up to 64 rows, the paged prefill kernel above."
            ),
            url=(
                "https://github.com/sgl-project/sglang/blob/"
                "9d547e19ff519f0d1b964b0b1c014d98dc65caf4/python/sglang/kernels/ops/attention/"
                "flash_mla_sm120.py"
            ),
        ),
    )
)

__all__ = ["KIND", "PagedSparseMlaArgs"]
