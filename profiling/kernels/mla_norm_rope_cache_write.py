"""MLA norm, RoPE and cache write."""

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

KIND = "mla_norm_rope_cache_write"


@dataclass(frozen=True)
class MlaNormRopeCacheWriteArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows processed together.")
    q_dim: int = arg(unit="elements", doc="Query latent width; 0 in the key-value half.")
    latent_dim: int = arg(unit="elements", doc="Key-value latent width; 0 in the query half.")
    rope_dim: int = arg(unit="elements", doc="Rotated key width; 0 in the query half.")
    cache_dtype: DType = arg(doc="Element type of the cached latent.")


DOC = KernelDoc(
    title="MLA norm, RoPE and cache write",
    summary=(
        "Normalize the MLA down-projections and either quantize the query or write the "
        "key-value row."
    ),
    description=(
        "One launch does one half. With q_dim it RMS-normalizes the query latent and "
        "quantizes it to FP8 with group scales. With latent_dim it normalizes the key- "
        "value latent, rotates the key RoPE part and writes both to a paged cache. "
    ),
    category="Attention",
    subcategory="MLA",
    formula=(
        "query half: FP8(RMSNorm(q)); logical bytes = T·(3·q_dim + q_dim/128)",
        "key-value half: cache row = quantize([RMSNorm(kv); RoPE(k)])",
        "logical bytes = T·(4·(latent_dim + rope_dim) + 352)",
        "GB/s = logical bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} The output is checked before timing.",
    caveats=("An indexer key written by the same launch is not covered.",),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.mla_token_ops_vllm",
            function_name="profile_mla_norm_rope_cache_write",
        ),
        table_name=KIND,
        args_schema=MlaNormRopeCacheWriteArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_100f"})),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary=(
                "vLLM nightly's (c314ea5e) norm_rope_quant with part q or kv, over its NVFP4 "
                "MLA cache."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/glm_loop/common/ops/kernels.py",
        ),
    )
)

__all__ = ["KIND"]
