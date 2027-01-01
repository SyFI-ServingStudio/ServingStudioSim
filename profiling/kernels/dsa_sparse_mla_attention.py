"""Sparse MLA attention kernel kind over DSA-selected cache tokens."""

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

KIND: str = "dsa_sparse_mla_attention"
MOVED_BYTES = RunnerRef("profiling.runners.attention.dsa_sparse_mla_attention", "moved_bytes")


@dataclass(frozen=True)
class DsaSparseMlaAttentionArgs(KernelArgs):
    num_queries: int = arg(unit="tokens", doc="Query tokens in the attention batch.")
    num_cache_tokens: int = arg(
        unit="tokens", doc="Cache tokens available to the selected indices."
    )
    num_heads: int = arg(unit="heads", doc="Query heads on this GPU.")
    num_kv_heads: int = arg(unit="heads", doc="KV heads shared by the query heads.")
    selected_k: int = arg(unit="tokens", doc="Selected index slots per query.")
    latent_dim: int = arg(unit="elements", doc="Compressed KV latent width.")
    rope_dim: int = arg(
        unit="elements", doc="Rotary-position width appended to the latent; 0 when there is none."
    )
    value_dim: int = arg(unit="elements", doc="Value and output width per head.")
    softmax_scale: float = arg(unit="multiplier", doc="Multiplier applied to attention scores.")
    q_dtype: DType = arg(doc="Query element type.")
    cache_dtype: DType = arg(doc="Compressed KV cache element type.")
    index_dtype: str = arg(doc="Element type of selected indices.")
    output_dtype: DType = arg(doc="Attention output element type.")
    valid_counts: str = arg(doc="Encoded valid selected-index count per query.")
    index_distribution: str = arg(doc="Pattern used to construct selected indices.")
    cache_layout: str = arg(doc="Layout of compressed KV values in the cache.")


DOC = KernelDoc(
    title="Sparse MLA attention",
    summary="Attend to the DSA-selected cache tokens for each query head.",
    description=(
        "In sparse MLA attention, each query head attends only to the cache "
        "tokens the DSA indexer selected. Scores use the compressed "
        "latent and the rotary part, if any; values are the latent. valid_counts sets "
        "how many of the selected_k slots each query uses, and the rest are "
        "masked. Queries and cache values are synthetic, and the selected "
        "indices follow index_distribution."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "O = softmax(softmax_scale · q · K_selectedᵀ) · V_selected",
        "D = latent_dim + rope_dim; Q = num_queries; H = num_heads; K = selected_k",
        "TFLOPS = 2·H·Σvalid_counts·(D + value_dim) / time",
        "logical bytes = bq·Q·H·D + 4·Q·K + bc·R·D + 2·Q·H·value_dim + 8·Q·H",
        "R = distinct cache tokens the selected indices name",
        "GB/s = logical bytes / time; bq = bc = 2 for BF16, 1 for FP8",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} "
        "Every launch of the call counts, for flashinfer_trtllm_fp8 with the fill "
        "that resets FlashInfer's tile counter. Setup and output checks run before "
        "timing."
    ),
    caveats=(
        "Selected positions and tensor values are constructed, not taken from "
        "an indexer or a serving KV cache.",
        "TFLOPS counts only valid slots; masked selected_k slots take time but do "
        "no attention work, except in sglang_flashmla_bf16, which is given each query's count.",
        "rope_dim is 64 (the cache holds latent and rope keys) or 0 (a rope-free "
        "latent), each with its own cache_layout: torch and vllm_flashmla_bf16 "
        "use token_major_mqa_bf16_latent_rope / token_major_mqa_bf16_latent, "
        "flashinfer_trtllm_fp8 hnd_paged_mqa_fp8_latent_rope / "
        "hnd_paged_mqa_fp8_latent, and sglang_flashmla_bf16 only "
        "token_major_mqa_bf16_latent_rope. Both FlashMLA backends need selected_k to be a "
        "multiple of FlashMLA's top-k tile: 128 on SM90, and 64 for a query of 64 heads or "
        "128 otherwise on SM10x.",
        "A cache token that several queries select is counted once in GB/s: after "
        "its first read it stays in L2.",
        "GB/s includes 8 bytes per query head for the max-logit and log-sum-exp"
        " outputs, even for backends that return only the attention output.",
        "2,889 B200 rows of flashinfer_trtllm_fp8 of 50 us and more that deployments read keep "
        "the times of an earlier timer. 1,028 pairs of an old and a new time in the same ranges "
        "of duration differ by at most 3.0% in a range's median; the largest single difference "
        "is 23%.",
    ),
    reference="profiling.runners.attention.dsa_sparse_mla_attention_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_sparse_mla_attention",
            function_name="profile_dsa_sparse_mla_attention_torch",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaAttentionArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="A PyTorch gather, score, softmax and value-reduction composite on BF16 inputs."
        ),
    )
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
            module_name="profiling.runners.attention.dsa_sparse_mla_attention",
            function_name="profile_dsa_sparse_mla_attention_flashinfer_trtllm_fp8",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaAttentionArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_batch_decode_with_kv_cache_mla in sparse mode, FP8 "
                "query and paged cache, on B200."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/mla/_core.py",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_flashmla_bf16",
        # FlashMLA's Arch::is_sm90a() / is_sm100f(): exactly SM90, or any SM10x.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_90a", "sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_sparse_mla_attention",
            function_name="profile_dsa_sparse_mla_attention_vllm_flashmla_bf16",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaAttentionArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=("vLLM's flash_mla_sparse_fwd on BF16 selected KV tokens."),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/flashmla.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_flashmla_bf16",
        # The small-heads kernel exists for SM10x only (`_small_heads_prefill_enabled`).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_sparse_mla_attention_sglang",
            function_name="profile_dsa_sparse_mla_attention_sglang_flashmla_bf16",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaAttentionArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary=(
                "SGLang's FlashMLA sparse forward over a BF16 cache with a learnable sink logit per"
                " head. Up to 32 heads use its small-heads kernel on a query padded to 64 heads,"
                " more are padded to 128. Slots past a query's valid count are not scanned."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/flash_mla_interface.py",
        ),
    )
)

for _backend, _summary in (
    (
        "flashinfer_prims_ts_nvfp4",
        "FlashInfer's prims_ts sparse MLA decode over vLLM's NVFP4 cache, planned as vLLM's"
        " nightly (c314ea5e) plans it: the smallest default CUDA graph size holding the"
        " queries. Its reduction launch, where the plan has one, counts. No LSE output.",
    ),
    (
        "vllm_sparse_decode_nvfp4",
        "vLLM's nightly (c314ea5e) decode kernel for two key banks under one softmax over an"
        " NVFP4 cache. selected_k is both banks' width; the last 128 slots are the second,"
        " window bank. A valid count is the context a query sees; each bank fills to its width.",
    ),
):
    register(
        KernelProfilerSpec(
            kernel_kind=KIND,
            backend=_backend,
            supports=BackendSupport(
                compute=frozenset({DType.FP8_E4M3}),
                kv=frozenset({DType.NVFP4_E2M1}),
                sm_targets=frozenset({"sm_100f"}),
            ),
            runner_ref=RunnerRef(
                module_name="profiling.runners.attention.dsa_sparse_mla_attention_nvfp4",
                function_name=f"profile_dsa_sparse_mla_attention_{_backend}",
            ),
            table_name=KIND,
            args_schema=DsaSparseMlaAttentionArgs,
            metric_family=MetricFamily.COMPUTE,
            batch_outlier_policy=BatchOutlierPolicy(),
            subprocess_env="vllm_nightly_env",
            doc=BackendDoc(
                summary=_summary,
                url="https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py",
            ),
        )
    )
