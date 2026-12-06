"""Block-selected MQA: a single FP8 cache vector is both K and the source of V."""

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

KIND = "sparse_shared_kv_mqa_attention"


@dataclass(frozen=True)
class SparseSharedKvMqaAttentionArgs(KernelArgs):
    num_rows: int = arg(unit="tokens", doc="Total query rows in this launch.")
    context_len: int = arg(
        unit="tokens", doc="Visible length including the final query in a group."
    )
    num_q_heads: int = arg(unit="heads", doc="Local query heads sharing one key/value vector.")
    qk_dim: int = arg(unit="elements", doc="Dimension of each query and cached vector.")
    rope_dim: int = arg(unit="elements", doc="Already-rotated prefix of the cached vector.")
    v_dim: int = arg(
        unit="elements", doc="Nonrotary suffix used as the value and output dimension."
    )
    block_size: int = arg(
        unit="tokens", doc="Tokens in a selected logical block and one cache page."
    )
    top_k_blocks: int = arg(
        unit="blocks", doc="Maximum selected blocks, including the local blocks."
    )
    rows_per_request: int = arg(
        unit="tokens",
        doc=(
            "Successive rows sharing pages: one for decode, verify width, or zero "
            "for a single prefill chunk."
        ),
    )
    q_dtype: DType = arg(doc="Element type of the query (unscaled FP8 E4M3).")
    kv_dtype: DType = arg(doc="Element type of the shared KV vector (unscaled FP8 E4M3).")


DOC = KernelDoc(
    title="Sparse shared-vector MQA",
    category="Attention",
    subcategory="DSA",
    summary="Attend to selected pages using the nonrotary suffix of each key as its value.",
    description=(
        "Each row supplies logical block IDs, gathered through its request's "
        "page table. The kernel masks padding and future tokens, takes an "
        "online softmax over all selected tokens, and writes BF16 output. "
        "Query/rotary prep, KV write and selection are separate operations."
    ),
    formula=(
        "O = softmax(Q K_selectedᵀ / √qk_dim) V_selected, where V = K[..., rope_dim:]",
        "FLOPs = 2 · num_q_heads · (qk_dim + v_dim) · sum(valid tokens per row)",
    ),
    default_metric="time_ms",
    method=CUPTI_METHOD + " All launches in the call count.",
    caveats=(
        (
            "Synthetic shuffled page tables and random selections, not a captured "
            "engine. Per-row first/current/previous blocks are included when "
            "available."
        ),
        (
            "GB/s counts logical selected KV bytes per row plus Q and BF16 output, "
            "not measured DRAM traffic; shared pages can be served from L2."
        ),
    ),
    reference="profiling.runners.attention.sparse_shared_kv_inputs",
)

# The vLLM profiler image includes both TileLang 0.1.12 and Triton. Each
# implementation is JIT-compiled for the current SM10x device.
for backend, summary, url in (
    (
        "triton",
        (
            "Block-indexed FP8 attention with parallel page splits and an LSE merge "
            "on underfilled shapes."
        ),
        None,
    ),
    (
        "fa4_paged_prefill",
        "Unswapped CuTe DSL SM100 sparse prefill with 4 KiB page TMA; two cooperating "
        "softmax warpgroups split each score tile and write FP8 probabilities to TMEM. "
        "Above 148 rows, persistent CTAs stream KV and MMA across rows, with a "
        "partly emulated exp2 and the row epilogue on the softmax warps. "
        "No separate V cache or remap.",
        "https://github.com/Dao-AILab/flash-attention/tree/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute",
    ),
    (
        "sm100_paged_umma",
        "Whole-page TMA and native unscaled FP8 UMMA. At 16 heads, selected tokens form the M "
        "dimension; at 128, two softmax warpgroups alternate score tiles with P in TMEM.",
        None,
    ),
    (
        "trtllm_selected_pages",
        "Comparator only. Remap, TRTLLM-Gen and the V-suffix store are timed together. "
        "Repeated selections of a partially visible tail page give incorrect outputs.",
        None,
    ),
    (
        "cute_paged_decode",
        "CuTe DSL paged shared-vector decode and speculative verification, including its merge.",
        None,
    ),
    (
        "gluon_paged_tcgen05",
        "Paged Gluon FP8 UMMA attention for decode and speculative verification.",
        None,
    ),
    (
        "split_decode",
        "Block-split FP8 MQA decode and multi-token verification, including partial reduction.",
        None,
    ),
    (
        "tilelang",
        "TileLang row-outer FP8 online softmax; one CTA per query/head tile.",
        "https://github.com/tile-ai/tilelang/blob/197b311a865db9f24311cf0afdd9208227ba7004/examples/deepseek_v32/sparse_mla_fwd_fp8.py",
    ),
):
    register(
        KernelProfilerSpec(
            kernel_kind=KIND,
            backend=backend,
            supports=BackendSupport(
                compute=frozenset({DType.FP8_E4M3}),
                kv=frozenset({DType.FP8_E4M3}),
                sm_targets=frozenset({"sm_100f"}),
            ),
            runner_ref=RunnerRef(
                module_name="profiling.runners.attention.sparse_shared_kv_mqa_attention",
                function_name=f"profile_{backend}",
            ),
            table_name=KIND,
            args_schema=SparseSharedKvMqaAttentionArgs,
            metric_family=MetricFamily.COMPUTE,
            batch_outlier_policy=BatchOutlierPolicy(),
            subprocess_env="vllm_env",
            doc=BackendDoc(summary=summary, url=url),
        )
    )
