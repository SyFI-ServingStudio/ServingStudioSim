"""Sparse grouped-query attention over a paged K/V cache, with a sigmoid output gate.

An indexer has already chosen, for every query row, which logical tokens it
attends: ``token_topk / compress_ratio`` complete groups of ``compress_ratio``
consecutive tokens, plus the causal tail of the group the query sits in. The
call looks those tokens up in the block table, gathers those tokens' keys and values from
the paged cache, runs an online softmax per query head (``num_q_heads /
num_kv_heads`` heads share one K/V head), and multiplies the result by
``sigmoid(gate)``. The lookup, the split-K partials and their merge belong to the
same public call.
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

KIND = "sparse_gqa_paged_attention"


@dataclass(frozen=True)
class SparseGqaPagedAttentionArgs(KernelArgs):
    num_rows: int = arg(unit="tokens", doc="Query rows attended in the call.")
    context_len: int = arg(
        unit="tokens", doc="Tokens visible to every row, the row's own token included."
    )
    num_q_heads: int = arg(unit="heads", doc="Query heads, each with a gate head.")
    num_kv_heads: int = arg(unit="heads", doc="K/V heads, each shared by a query group.")
    head_dim: int = arg(unit="elements", doc="Width of each query, key and value head.")
    token_topk: int = arg(unit="tokens", doc="Tokens selected from complete groups per row.")
    compress_ratio: int = arg(unit="tokens", doc="Tokens per compressed group.")
    q_dtype: DType = arg(doc="Element type of the queries; the gate and output are BF16.")
    kv_dtype: DType = arg(doc="Element type of the paged K/V cache.")


DOC = KernelDoc(
    title="Sparse GQA paged attention",
    summary=(
        "Attend each query row to its indexer-selected tokens in a paged K/V cache "
        "and apply the sigmoid output gate."
    ),
    description=(
        "Each row selects min(⌊context_len/ratio⌋, token_topk/ratio) complete "
        "groups of ratio tokens, scattered at random over its visible context, "
        "plus the causal tail of its own open group. The call reads only those "
        "tokens' keys and values through the block table. It splits the selection "
        "into split-K partials when there are few rows, then merges them; the "
        "configuration is the production table for this GPU. Every row is its own "
        "request, with pages drawn at random from a pool larger than L2."
    ),
    category="Attention",
    subcategory="Sparse GQA",
    formula=(
        "S = min(⌊c/r⌋, k/r)·r + (c mod r): tokens attended per row",
        "out = BF16(softmax(q·Kₛᵀ/√d)·Vₛ) · sigmoid(gate)",
        "TFLOPS = 4 · num_rows · num_q_heads · head_dim · S / time",
        "GB/s = num_rows · S · num_kv_heads · 2 · head_dim · bytes(kv) / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Every launch of the call counts: the page lookup of all rows "
        "(part of the attention for the fewest rows), the attention and, when it "
        "splits, the merge. The output is checked against a PyTorch reference first."
    ),
    caveats=(
        "Selected groups are uniform random over the visible context, not a real "
        "indexer's choice; contiguous selections (context ≤ token_topk) read faster.",
        "Every row sits at position context_len − 1. The rows of one real request "
        "share its pages; here every row has its own.",
        "FP8 caches use per-tensor scales of 1.",
        "GB/s counts selected K/V bytes once; queries, gates, indices and the "
        "split-K workspace are excluded.",
    ),
    reference="profiling.runners.attention.sparse_gqa_paged_attention_reference",
)


# On Blackwell an FP8 cache takes the kernel of qsa_fp8.py, anything else that of
# qsa.py; the public call picks.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP8_E4M3}),
            kv=frozenset({DType.BF16, DType.FP8_E4M3}),
            min_compute_capability=(8, 9),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.sparse_gqa_paged_attention_vllm_triton",
            function_name="profile_sparse_gqa_paged_attention_vllm_triton",
        ),
        table_name=KIND,
        args_schema=SparseGqaPagedAttentionArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's qsa_sparse_paged_attention: split-K Triton partials plus merge, gate fused."
            ),
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/models/qwen4_exp/nvidia/ops/qsa.py",
        ),
    )
)

__all__ = ["KIND", "SparseGqaPagedAttentionArgs"]
