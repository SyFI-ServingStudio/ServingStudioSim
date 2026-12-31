"""MoE expert selection by sigmoid score plus a correction bias."""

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

KIND = "moe_grouped_topk"


@dataclass(frozen=True)
class MoeGroupedTopkArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Tokens whose router logits are selected.")
    num_experts: int = arg(unit="experts", doc="Experts scored for each token.")
    top_k: int = arg(unit="experts", doc="Experts selected per token.")
    dtype: DType = arg(doc="Element type of the router logits.")


DOC = KernelDoc(
    title="Sigmoid MoE routing with a correction bias",
    summary="Select experts by sigmoid score plus a per-expert bias and scale their weights.",
    description=(
        "The step after the router projection. Each logit becomes a sigmoid score; the top_k "
        "experts are those with the largest score plus correction bias. Their weights are the "
        "scores without the bias, normalized to sum to one and multiplied by a constant. All "
        "experts form one group."
    ),
    category="MoE",
    subcategory="Routing and combine",
    formula=(
        "s = sigmoid(logits); ids = argtop_k(s + bias)",
        "weights = scale · s[ids] / sum(s[ids])",
        "GB/s = (4·(num_tokens·(num_experts + 2·top_k) + num_experts) + num_tokens) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} Weights and IDs are checked against PyTorch before timing.",
    caveats=(
        "Logits and bias are random.",
        "The call also reads a padding flag per token; no token is padding.",
    ),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.moe_grouped_topk_vllm",
            function_name="profile_moe_grouped_topk",
        ),
        table_name=KIND,
        args_schema=MoeGroupedTopkArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=frozenset({DType.FP32})),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary=(
                "vLLM nightly's (c314ea5e) grouped_topk with one group: one launch, of a "
                "different kernel at few tokens than at many."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/csrc/moe/grouped_topk_kernels.cu",
        ),
    )
)

__all__ = ["KIND"]
