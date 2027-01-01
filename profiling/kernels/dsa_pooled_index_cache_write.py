"""Prefill write of pooled DSA index keys: whole pools of a chunk into the index cache.

``dsa_pooled_index_cache_update`` is the decode step: per request it also adds the new
tokens to a ring and pools what they complete. Here the raw keys lie in the chunk, one
program writes each pool, and the only size is the number of pools.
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

KIND = "dsa_pooled_index_cache_write"


@dataclass(frozen=True)
class DsaPooledIndexCacheWriteArgs(KernelArgs):
    num_pools: int = arg(unit="pools", doc="Pools written, over all requests of the step.")
    pool_size: int = arg(unit="tokens", doc="Tokens compressed into one cached index key.")
    index_dim: int = arg(unit="elements", doc="Elements in each index key.")
    block_size: int = arg(unit="pools", doc="Pooled keys stored in each cache page.")
    input_dtype: DType = arg(doc="Element type of the raw token keys.")
    cache_dtype: DType = arg(doc="Element type of the cached pooled keys.")


DOC = KernelDoc(
    title="Pooled indexer key prefill write",
    summary="Compress each pool of a prefill chunk's raw index keys into one cached FP8 key.",
    description=(
        "Two learned index_dim × index_dim projections turn a pool's BF16 raw keys into values "
        "and gate scores. A softmax over the pool, per element, of score plus a learned bias "
        "weighs the values; their sum is RMS-normalized, rotated by RoPE at the pool's first "
        "position in its last 64 elements and by a 128-point Hadamard transform, and stored as "
        "FP8 with one power-of-two FP32 scale in a page-planar cache page."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "pooled = RMSNorm(Σ_slot softmax_slot(G·key + bias) · V·key)",
        "cache = FP8(H128 · RoPE(pooled) / s), s = 2^ceil(log2(max|H128 · RoPE(pooled)| / 448))",
        "GB/s = num_pools · (2 · pool_size · index_dim + index_dim + 4) / time",
    ),
    default_metric="time_ms",
    method=f"{CUPTI_METHOD} One launch. The written keys are checked against PyTorch first.",
    caveats=(
        "Positions stay below 105,616, where the kernel's sin and cos turn slower.",
        "GB/s counts the raw keys and the cached keys with their scales, not the projections.",
    ),
    reference="profiling.runners.attention.dsa_pooled_index_sglang_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_triton",
        # Triton lowers the tl.float8e4nv cache store only on SM89+.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.FP8_E4M3}),
            min_compute_capability=(8, 9),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_pooled_index_sglang",
            function_name="profile_dsa_pooled_index_cache_write_sglang_triton",
        ),
        table_name=KIND,
        args_schema=DsaPooledIndexCacheWriteArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(summary="SGLang's indexpool_pool_write: one Triton program per pool."),
    )
)

__all__ = ["KIND", "DsaPooledIndexCacheWriteArgs"]
