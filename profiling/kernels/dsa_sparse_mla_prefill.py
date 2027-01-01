"""Varlen sparse-MLA prefill over one request batch."""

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

KIND = "dsa_sparse_mla_prefill"
MOVED_BYTES = RunnerRef("profiling.runners.attention.dsa_sparse_mla_prefill", "moved_bytes")


@dataclass(frozen=True)
class DsaSparseMlaPrefillArgs(KernelArgs):
    query_context_pairs: tuple[tuple[int, int], ...] = arg(
        doc="Query-token count and ending context length for each prefill request."
    )
    num_heads: int = arg(unit="heads", doc="Query heads on this GPU.")
    num_kv_heads: int = arg(unit="heads", doc="KV heads shared by the query heads.")
    selected_k: int = arg(unit="tokens", doc="Selected index slots per query.")
    latent_dim: int = arg(unit="elements", doc="Compressed KV latent width.")
    rope_dim: int = arg(unit="elements", doc="Rotary-position width appended to the latent.")
    value_dim: int = arg(unit="elements", doc="Value and output width per head.")
    softmax_scale: float = arg(unit="multiplier", doc="Multiplier applied to attention scores.")
    q_dtype: DType = arg(doc="Query element type.")
    cache_dtype: DType = arg(doc="Compressed KV cache element type.")
    index_dtype: str = arg(doc="Element type of selected indices.")
    output_dtype: DType = arg(doc="Attention output element type.")
    index_distribution: str = arg(doc="Pattern used to construct selected indices.")
    cache_layout: str = arg(doc="Layout of compressed KV values in the cache.")


DOC = KernelDoc(
    title="Sparse MLA prefill",
    summary="Attend to selected compressed KV tokens for a batch of prefill queries.",
    description=(
        "Sparse MLA attention for a prefill batch on B200, where "
        "requests differ in new-query count and context length. Each "
        "query_context_pairs entry gives one request's query count and final "
        "context length; its query rows are the last positions of that context,"
        " and each attends to up to selected_k causal positions."
        " flashinfer_trtllm_fp8 sends all rows to FlashInfer in one call, each as a"
        " one-token decode row. vllm_flashmla_upconvert_bf16 is vLLM's"
        " FLASHMLA_SPARSE prefill path: it gathers every request's whole context"
        " from the FP8 (fp8_ds_mla) cache into a BF16 workspace, then runs"
        " FlashMLA's BF16 sparse prefill over it."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "valid_count[position] = min(position + 1, selected_k), per request and "
        "zero-based position",
        "O = softmax(softmax_scale · q · K_selectedᵀ) · V_selected",
        "Q = Σ request query counts; H = num_heads; K = selected_k; D = latent_dim + rope_dim",
        "TFLOPS = 2·H·Σvalid_counts·(D + value_dim) / time",
        "logical bytes = Q·H·D + 4·Q·K + R·D + 2·Q·H·value_dim + 8·Q·H",
        "R = distinct cache tokens the selected indices name",
        "GB/s = logical bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} "
        "Every launch of the call counts: for flashinfer_trtllm_fp8 the fill that "
        "resets FlashInfer's tile counter and the attention kernel, for "
        "vllm_flashmla_upconvert_bf16 the gather, the "
        "FlashMLA sparse prefill and the output copy. Query, cache, indices and "
        "workspace are built first, and one call checks the output before "
        "timing."
    ),
    caveats=(
        "Selected positions follow index_distribution within each row's causal "
        "range; they are not recorded indexer selections. Those spread wider than "
        "recent_contiguous, which changes GB/s but not the time while the rows a launch "
        "reads fit L2: on B200 fully scattered rows took within 4% of it over 262,144 "
        "different cache rows, and 1.7 to 1.9 times as long over 524,288. Recorded "
        "selections of one model at 65,000 to 230,000 tokens of context named 24,000 "
        "to 60,000 different rows for 512 to 2,048 queries and up to 117,000 for 8,192 (medians).",
        "flashinfer_trtllm_fp8's output check covers shape and finiteness only. "
        "vllm_flashmla_upconvert_bf16 checks sampled workspace rows against a Torch"
        " dequantization and sampled query rows against Torch softmax attention.",
        "vllm_flashmla_upconvert_bf16 splits requests into chunks of at most "
        "2,097,152 summed context rows, vLLM's workspace (factor 2 x max_model_len)"
        " at max_model_len 1M; a deployment with a smaller max_model_len has a "
        "smaller workspace (5 x up to 256k) and so more chunks. Its query is BF16, "
        "not FP8, and its fp8_ds_mla cache row is 656 bytes, not 576; neither the query-quant slot "
        "nor KV capacity changes with the backend.",
        "A key that several queries read is counted once per launch in GB/s: after its first "
        "read it is in L2, or could be: a launch that takes the keys a block at a time keeps "
        "each block there until every query has read it.",
        "TFLOPS counts only valid slots; masked selected_k slots take time but do "
        "no attention work. GB/s includes 8 bytes per query head for outputs this "
        "call does not return. For vllm_flashmla_upconvert_bf16 the bytes use BF16"
        " q and cache reads and add 656 + 1152 bytes per gathered context token and "
        "4·Q·H·value_dim for the output copy.",
    ),
    # This kind has no separate PyTorch reference implementation.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_fp8",
        # TRTLLM-GEN sparse MLA (fmhaSm100) runs only on the SM10x family.
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            kv=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_sparse_mla_prefill",
            function_name="profile_dsa_sparse_mla_prefill_flashinfer_trtllm_fp8",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_batch_decode_with_kv_cache_mla in sparse mode over a"
                " ragged prefill batch, FP8 query and paged cache."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/mla/_core.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_flashmla_upconvert_bf16",
        # vLLM's FLASHMLA_SPARSE prefill over an FP8 cache: the cache is FP8
        # (fp8_ds_mla) and upconverted to BF16 inside the boundary, so the
        # backend serves the same FP8 query/cache config as the FlashInfer row.
        # FlashMLA's sparse prefill builds for SM90 and SM10x; the FP8 cache
        # gather and this head/top-k tiling are SM10x-measured only.
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            kv=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_sparse_mla_prefill_flashmla",
            function_name="profile_dsa_sparse_mla_prefill_vllm_flashmla_upconvert_bf16",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM FLASHMLA_SPARSE prefill: cp_gather_and_upconvert_fp8_kv_cache of every"
                " prefill request's fp8_ds_mla context to a BF16 workspace, FlashMLA"
                " flash_mla_sparse_fwd (BF16, topk_length) over it, then the output copy."
                " The gather copies the whole context, so a longer context is more work even"
                " when no query selects more rows."
                " Needs 64 or 128 heads and selected_k a multiple of FlashMLA's top-k tile."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/mla/flashmla_sparse.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_nvfp4_gather_flash_attention",
        # vLLM `_supports_nvfp4_fa4_prefill`: SM100 only.
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            kv=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_sparse_mla_prefill_nvfp4",
            function_name="profile_dsa_sparse_mla_prefill_vllm_nvfp4",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary=(
                "vLLM's nightly (c314ea5e) over an NVFP4 cache: gather every request's rows"
                " into an FP8 workspace, remap the top-k ids to it, run FlashAttention's"
                " one-CTA FP8 sparse MLA kernel, and zero the rows that selected nothing."
                " A window is a pair whose context is the span it reaches."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/nvfp4_kv_gather.py",
        ),
    )
)

__all__ = ["DsaSparseMlaPrefillArgs", "KIND"]
