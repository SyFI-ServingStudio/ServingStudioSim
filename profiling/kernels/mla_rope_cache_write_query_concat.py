"""RoPE on queries and keys, the KV cache write and the query's two parts joined, in one launch."""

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

KIND = "mla_rope_cache_write_query_concat"


@dataclass(frozen=True)
class MlaRopeCacheWriteQueryConcatArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Query rows, each with the KV row of its token.")
    num_heads: int = arg(unit="heads", doc="Query heads on this GPU.")
    latent_dim: int = arg(unit="elements", doc="Width of the KV latent and of an absorbed query.")
    rope_dim: int = arg(unit="elements", doc="Width of the rotated part of a query or key.")
    dtype: DType = arg(doc="Element type of the queries, the KV rows and the cache.")


DOC = KernelDoc(
    title="MLA RoPE, cache write and query concat",
    summary="Rotate queries and keys, write the KV rows to the cache and join each query's parts.",
    description=(
        "The last step before sparse MLA over a cache that keeps latent and rotary key side by "
        "side. Each query head arrives in two parts, absorbed into the latent space and "
        "unrotated; the second is rotated and both are written next to each other. Each token's "
        "key is rotated too, and its latent and key go to the token's cache slot. "
        "mla_norm_rope_cache_write does the key-value half together with its norm, and has no "
        "query half of this kind."
    ),
    category="Attention",
    subcategory="MLA",
    formula=(
        "q_out[t, h] = [q_latent[t, h]; RoPE(q_rope[t, h])]",
        "cache[slot[t]] = [kv_latent[t]; RoPE(k_rope[t])]",
        "GB/s = num_tokens · (4 · (num_heads + 1) · (latent_dim + rope_dim) + 4 · rope_dim + 16)"
        " / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} One launch. The query and the cache rows are checked against a PyTorch "
        "rotation before timing."
    ),
    caveats=(
        "The query is written into the first num_heads heads of the wider buffer the attention "
        "kernel reads (64 heads up to 32 heads, else 128). The heads past them are zero from "
        "before and are not written.",
        "Slots are random and distinct, positions random, as for tokens of different requests.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_jit",
        # `mla_fused_prep_ready`: SM10 and later.
        supports=BackendSupport(compute=frozenset({DType.BF16}), min_compute_capability=(10, 0)),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.mla_prep_sglang",
            function_name="profile_mla_rope_cache_write_query_concat_sglang_jit",
        ),
        table_name=KIND,
        args_schema=MlaRopeCacheWriteQueryConcatArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary="SGLang's fused_mla_rope64_kv512_qpad CUDA launch (latent 512, rotary 64).",
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/mla_fused_prep.py",
        ),
    )
)

__all__ = ["KIND", "MlaRopeCacheWriteQueryConcatArgs"]
