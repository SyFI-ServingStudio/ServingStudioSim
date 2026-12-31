"""Softmax merge of two attention outputs over disjoint key sets."""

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

KIND = "attention_state_merge"


@dataclass(frozen=True)
class AttentionStateMergeArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Query rows merged together.")
    num_heads: int = arg(unit="heads", doc="Attention heads per row.")
    head_dim: int = arg(unit="elements", doc="Output width per head.")
    dtype: DType = arg(doc="Element type of the attention outputs.")


DOC = KernelDoc(
    title="Attention state merge",
    summary="Merge two attention outputs over disjoint keys into the output over all of them.",
    description=(
        "A query that attends two key sets in two launches gets one output and one "
        "log-sum-exp per head from each. This launch weights the two outputs by their "
        "share of the softmax, which gives the output over both sets."
    ),
    category="Attention",
    subcategory="MLA",
    formula=(
        "O = (O₁·exp(L₁) + O₂·exp(L₂)) / (exp(L₁) + exp(L₂))",
        "logical bytes = num_tokens · num_heads · (3 · 2 · head_dim + 2 · 4)",
        "GB/s = logical bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} The output is checked against Torch before timing.",
    caveats=("Outputs and log-sum-exps are random; no head has an empty key set.",),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.attention_state_merge_vllm",
            function_name="profile_attention_state_merge_vllm_triton",
        ),
        table_name=KIND,
        args_schema=AttentionStateMergeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary="vLLM nightly's (c314ea5e) merge_banks Triton call, one program per head.",
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/glm_loop/common/ops/kernels.py",
        ),
    )
)

__all__ = ["KIND"]
