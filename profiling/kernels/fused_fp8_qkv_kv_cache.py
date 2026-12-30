"""SGLang fused Q quantization and paged K/V store to separate E4M3 pools."""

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

KIND = "fused_fp8_qkv_kv_cache"


@dataclass(frozen=True)
class FusedFp8QkvKvCacheArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="New token rows.")
    num_qo_heads: int = arg(unit="heads", doc="Local query heads.")
    num_kv_heads: int = arg(unit="heads", doc="Local key and value heads.")
    head_dim: int = arg(unit="elements", doc="Elements per head.")
    dtype: DType = arg(doc="Q, K and V input dtype (BF16).")


DOC = KernelDoc(
    title="Fused FP8 QKV quantization and KV store",
    summary="Convert Q to E4M3 and write E4M3 keys and values at int64 token slots.",
    description=(
        "One launch reads BF16 Q/K/V, returns FP8 Q, and writes K and V to separate "
        "pools. The caller supplies one physical slot per token and unit K/V scales."
    ),
    category="Attention",
    subcategory="MHA / GQA",
    formula=("bytes = tokens × (3 × (Q heads + 2 × KV heads) × head dim + 8)",),
    default_metric="memory_bandwidth_gbps",
    method=CUPTI_METHOD,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang",
        supports=BackendSupport(compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_100f"})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.fused_fp8_qkv_kv_cache",
            function_name="profile_fused_fp8_qkv_kv_cache",
        ),
        table_name=KIND,
        args_schema=FusedFp8QkvKvCacheArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(summary="SGLang fused_fp8_qkv_kv_cache with a non-null query."),
    )
)
