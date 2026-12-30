"""One row to every residual stream, or the mean of the streams back to one row."""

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

KIND = "residual_stream_map"


@dataclass(frozen=True)
class ResidualStreamMapArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows of the call.")
    operation: str = arg(
        doc="broadcast copies one row to every stream; mean averages the streams into one row."
    )
    hidden_size: int = arg(unit="elements", doc="Elements of one stream's row.")
    num_streams: int = arg(unit="streams", doc="Residual streams kept per token.")
    dtype: DType = arg(doc="Element type of the rows.")


DOC = KernelDoc(
    title="Residual stream broadcast and mean",
    summary="Copy a token's row to all its residual streams, or average the streams into one row.",
    description=(
        "A model with hyper-connections keeps several residual streams per token. A tensor "
        "without streams, such as the token embedding, is copied to all of them before the first "
        "layer; where a consumer takes one row per token, such as a speculative drafter that "
        "reads the target's hidden states, the streams are averaged."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "broadcast: streamₖ = x for every k; mean: y = Σₖ streamₖ / num_streams",
        "GB/s = 2 · num_tokens · (num_streams + 1) · hidden_size / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} One launch. The broadcast is checked bit for bit and the mean against "
        "an fp32 PyTorch mean."
    ),
    caveats=(
        "sglang_triton has a mean kernel for four streams whose width is a multiple of 1,024; "
        "torch_sglang has no mean.",
    ),
    reference=None,
)

for _backend, _function, _summary in (
    (
        "sglang_triton",
        "profile_residual_stream_map_sglang_triton",
        "SGLang's hc_broadcast and mhc_stream_mean (Triton).",
    ),
    (
        "torch_sglang",
        "profile_residual_stream_map_torch",
        "Eager PyTorch repeat, how SGLang's drafter opens its streams. Broadcast only.",
    ),
):
    register(
        KernelProfilerSpec(
            kernel_kind=KIND,
            backend=_backend,
            supports=BackendSupport(compute=frozenset({DType.BF16})),
            runner_ref=RunnerRef(
                module_name="profiling.runners.mhc.residual_stream_map_sglang",
                function_name=_function,
            ),
            table_name=KIND,
            args_schema=ResidualStreamMapArgs,
            metric_family=MetricFamily.COMPUTE,
            batch_outlier_policy=BatchOutlierPolicy(),
            subprocess_env="sglang_env",
            doc=BackendDoc(
                summary=_summary,
                url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/layernorm/mhc.py",
            ),
        )
    )

__all__ = ["KIND", "ResidualStreamMapArgs"]
