"""DSA index-key quantization and page-planar cache append kernel kind."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND: str = "dsa_index_cache_append"


@dataclass(frozen=True)
class DsaIndexCacheAppendArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="New index-key tokens written to the cache.")
    index_dim: int = arg(unit="elements", doc="Elements in each index key.")
    block_size: int = arg(unit="tokens", doc="Tokens stored in each cache page.")
    quant_block_size: int = arg(unit="elements", doc="Key elements sharing one scale.")
    input_dtype: DType = arg(doc="Element type of the input index keys.")
    cache_dtype: DType = arg(doc="Element type of the cached index keys.")
    scale_format: str = arg(doc="Encoding of each quantization scale.")
    cache_format: str = arg(doc="Page-planar layout of cached keys and scales.")


DOC = KernelDoc(
    title="Indexer key cache append",
    summary="Quantize new DSA index keys and write them into a paged FP8 or FP4 cache.",
    description=(
        "The DSA indexer stores each new index key in a paged FP8 or FP4 cache "
        "for later scoring. Within a page, keys and their scales sit in "
        "separate planes, and a slot mapping scatters tokens across pages. "
        "torch and vllm_cuda quantize BF16 keys as given; SGLang's fused call "
        "also applies LayerNorm and RoPE to the keys before storing them. Its FP4 call applies "
        "RMSNorm and RoPE and writes a 4-bit key of 68 bytes; with 128 keys on a page, every "
        "other row belongs to a key that the next row completes, and stores nothing."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "cache[slot] = FP8(key / scale), one scale per quant_block_size elements",
        "groups = index_dim / quant_block_size",
        "B = num_tokens · (2 · index_dim + 8 + index_dim + 4 · groups)",
        "GB/s = B / time; SGLang adds 4 · 64 bytes per token of RoPE-table reads",
        "FP4: GB/s = (2 · index_dim · num_tokens + 68 · stored keys) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        "CUPTI kernel time with the L2 cache flushed before each call. torch "
        "counts every launch of its call after five warm-up calls, vllm_cuda "
        "only indexer_k_quant_and_cache_kernel, and SGLang every launch of its "
        "call after one setup call."
    ),
    caveats=(
        "torch and vllm_cuda round scales to powers of two (UE8M0); SGLang "
        "keeps FP32 scales and also runs LayerNorm and RoPE, so its rows cover "
        "more work.",
        "GB/s counts logical key, slot, scale and cache bytes, not torch "
        "intermediates or physical transactions.",
    ),
    reference="profiling.runners.attention.dsa_index_cache_append_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_index_cache_append",
            function_name="profile_dsa_index_cache_append_torch",
        ),
        table_name=KIND,
        args_schema=DsaIndexCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="PyTorch quantization and scattered page writes as a multi-launch composite."
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_index_cache_append",
            function_name="profile_dsa_index_cache_append_vllm_cuda",
        ),
        table_name=KIND,
        args_schema=DsaIndexCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM indexer_k_quant_and_cache: one CUDA launch for FP8 "
                "quantization and page writes."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/cache_kernels.cu",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_fused_norm_rope_store",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_index_cache_append",
            function_name="profile_dsa_index_cache_append_sglang_fused_norm_rope_store",
        ),
        table_name=KIND,
        args_schema=DsaIndexCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang fused_k_indexer_norm_rope_store: LayerNorm, RoPE, FP8 "
                "quantization and page writes in one call."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/dsa/indexer_k.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_norm_rope_fp4_store",
        supports=BackendSupport(compute=frozenset({DType.BF16}), kv=frozenset({DType.MXFP4_E2M1})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_index_cache_append_fp4_sglang",
            function_name="profile_dsa_index_cache_append_sglang_norm_rope_fp4_store",
        ),
        table_name=KIND,
        args_schema=DsaIndexCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's index_k_norm_rope_pack_store: RMSNorm, RoPE, FP4 packing and page writes "
                "in one launch."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/dsv4/fp4_indexer_rope.py",
        ),
    )
)
