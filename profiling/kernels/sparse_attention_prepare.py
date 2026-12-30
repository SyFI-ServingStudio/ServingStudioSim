"""Prepare one sparse-attention layer: the attention's Q, K, V and gate, and its indexer's.

One launch reads the layer's packed projection. For the attention it applies
Gemma RMSNorm (weight + 1) and NeoX RoPE to Q and K, copies the gate out and
stores K and V in the paged cache. For the indexer it normalizes and rotates the
queries, mean-pools every completed group of ``compress_ratio`` raw keys into the
compressed key cache, and keeps the last ``ring_size`` raw keys of each request
in a ring for groups that straddle steps.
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

KIND = "sparse_attention_prepare"


@dataclass(frozen=True)
class SparseAttentionPrepareArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Tokens in the step.")
    num_q_heads: int = arg(unit="heads", doc="Attention query heads, each with a gate head.")
    num_kv_heads: int = arg(unit="heads", doc="Attention K/V heads.")
    head_dim: int = arg(unit="elements", doc="Width of each attention head.")
    index_heads: int = arg(unit="heads", doc="Indexer query heads; the indexer has one key head.")
    index_head_dim: int = arg(
        unit="elements", doc="Width of each indexer head; RoPE rotates half of it, in both."
    )
    compress_ratio: int = arg(unit="tokens", doc="Raw keys pooled into one compressed key.")
    ring_size: int = arg(unit="tokens", doc="Raw keys kept per request between steps.")
    input_dtype: DType = arg(doc="Element type of the packed projection and the gate.")
    kv_dtype: DType = arg(doc="Element type of the K/V cache and the attention queries.")
    index_dtype: DType = arg(doc="Element type of the compressed keys and the indexer queries.")


DOC = KernelDoc(
    title="Sparse attention prepare",
    summary=(
        "Normalize, rotate and store a sparse-attention layer's Q, K and V, and its "
        "indexer's queries and pooled keys, in one launch."
    ),
    description=(
        "The packed projection row holds the attention's Q and gate head by head, "
        "then K, V, the indexer's queries and its one raw key. One grid holds three "
        "sorts of programs: one per completed key group (at least one per request, "
        "which commits the raw-key ring), tiles of indexer queries, and one per token "
        "and attention head. The measured step is one sequence of num_tokens new "
        "tokens starting at position 0."
    ),
    category="Attention",
    subcategory="Sparse GQA",
    formula=(
        "q' = RoPE(GemmaRMSNorm(q)); k' = RoPE(GemmaRMSNorm(k)); "
        "k_c = RoPE(GemmaRMSNorm(mean_ratio(k_index)))",
        "read = 2·(q_heads + kv_heads)·head_dim + (index_heads + 1)·index_head_dim elements a token",
        "GB/s = num_tokens · (read·bytes(in) + q_heads·head_dim·(bytes(kv) + bytes(in)) "
        "+ 2·kv_heads·head_dim·bytes(kv) + index_heads·index_head_dim·bytes(index)) / time",
    ),
    default_metric="time_ms",
    method=f"{CUPTI_METHOD} The one launch of the public call is counted.",
    caveats=(
        "Text positions only (one position row); multimodal RoPE positions are not measured.",
        "A decode batch commits one ring per request, which one sequence does once.",
        "GB/s excludes the compressed-key and ring writes and the metadata.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16, DType.FP8_E4M3}),
            min_compute_capability=(8, 9),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.sparse_attention_prepare_vllm_triton",
            function_name="profile_sparse_attention_prepare_vllm_triton",
        ),
        table_name=KIND,
        args_schema=SparseAttentionPrepareArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused qsa_prepare Triton kernel.",
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py",
        ),
    )
)

__all__ = ["KIND", "SparseAttentionPrepareArgs"]
