"""Prepare one QSA attention step in one launch: the indexer half and the main half.

The indexer half normalizes and rotates the indexer queries (written in the
indexer cache dtype), mean-pools each completed group of ``compress_ratio`` raw
keys into the compressed key cache (normalized and rotated at the group's first
position), and keeps the last ``ring_size`` raw keys of each request in a ring.
The main half applies Gemma RMSNorm and partial NeoX RoPE to every main query
and key head, copies the gate, writes K and V into the paged main cache, and
returns the main queries in the cache dtype.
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

KIND = "qsa_prepare"


@dataclass(frozen=True)
class QsaPrepareArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Tokens in the step.")
    num_heads: int = arg(unit="heads", doc="Indexer query heads.")
    head_dim: int = arg(unit="elements", doc="Width of each indexer head; RoPE rotates half.")
    compress_ratio: int = arg(unit="tokens", doc="Raw keys pooled into one compressed key.")
    ring_size: int = arg(unit="tokens", doc="Raw keys kept per request between steps.")
    main_q_heads: int = arg(unit="heads", doc="Main attention query heads, each with a gate.")
    main_kv_heads: int = arg(unit="heads", doc="Main attention K/V heads.")
    main_head_dim: int = arg(unit="elements", doc="Width of each main attention head.")
    input_dtype: DType = arg(doc="Element type of the projected inputs.")
    cache_dtype: DType = arg(doc="Element type of the indexer queries and compressed keys.")
    kv_dtype: DType = arg(doc="Element type of the main K/V cache and the main queries.")


DOC = KernelDoc(
    title="QSA prepare",
    summary=(
        "One launch preparing a QSA step: indexer queries and compressed keys, then main "
        "Q/K norm, RoPE, gate and the K/V cache write."
    ),
    description=(
        "The fused Triton kernel runs one program per completed key group, query "
        "tiles for the indexer, and one program per (token, main head) in a single "
        "grid. The measured step is one sequence of num_tokens new tokens starting "
        "at position 0, with main K/V slots on consecutive pages."
    ),
    category="Attention",
    subcategory="Sparse GQA",
    formula=(
        "q' = RoPE(GemmaRMSNorm(q)); k_c = RoPE(GemmaRMSNorm(mean_ratio(k)))",
        "GB/s = num_tokens · ((num_heads+1)·head_dim·bytes(in) + num_heads·head_dim·"
        "bytes(cache) + 2·(main_q_heads+main_kv_heads)·main_head_dim·bytes(in) + "
        "main_q_heads·main_head_dim·(bytes(kv)+bytes(in)) + "
        "2·main_kv_heads·main_head_dim·bytes(kv)) / time",
    ),
    default_metric="time_ms",
    method=f"{CUPTI_METHOD} The one launch of the public call is counted.",
    caveats=(
        "Text positions only (one position row); multimodal RoPE positions are not measured.",
        "FP8 caches use per-tensor scales of 1.",
        "GB/s excludes the ring writes and the metadata.",
    ),
    reference=None,
)


# Portable Triton (upstream models/qwen4_exp/nvidia/ops/qsa_prepare.py).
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
            module_name="profiling.runners.attention.qsa_prepare_vllm_triton",
            function_name="profile_qsa_prepare_vllm_triton",
        ),
        table_name=KIND,
        args_schema=QsaPrepareArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused qsa_prepare Triton kernel (indexer and main halves).",
            url="https://github.com/vllm-project/vllm/blob/d38892d99d/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py",
        ),
    )
)

__all__ = ["KIND", "QsaPrepareArgs"]
