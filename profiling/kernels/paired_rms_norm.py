"""Two Gemma RMSNorms of different widths over the same rows, in one launch."""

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

KIND = "paired_rms_norm"


@dataclass(frozen=True)
class PairedRmsNormArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows of both inputs.")
    first_hidden_size: int = arg(unit="elements", doc="Features per row of the first input.")
    second_hidden_size: int = arg(unit="elements", doc="Features per row of the second input.")
    hidden_dtype: DType = arg(doc="Element type of the inputs, weights and outputs.")


DOC = KernelDoc(
    title="Paired RMSNorm",
    summary="RMS-normalize two inputs of different widths in one launch.",
    description=(
        "Two inputs with the same rows but their own widths are each normalized by "
        "the RMS of the whole row and scaled by their own Gemma (1 + w) weight, into "
        "two contiguous outputs. An MTP layer runs it on the token embedding and the "
        "target's residual streams, whose projections differ. One Triton program per "
        "row. Inputs are seeded random bf16 rows."
    ),
    category="Normalization",
    subcategory="RMSNorm",
    formula=(
        "y_i = x_i / √(mean(x_i²) + ε) · (1 + w_i), per token, for i = 1, 2",
        "GB/s = 2 · (2·num_tokens + 1) · (first_hidden_size + second_hidden_size) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Three warm-up calls and a comparison with an independent "
        "PyTorch reference precede capture; every launch of the call is counted."
    ),
    caveats=(),
    reference="profiling.runners.norm.gemma_rms_norm_reference",
)


# A portable Triton kernel (bf16 storage, fp32 math, no tensor cores); Triton
# lowers bf16 only on SM80+. Programmatic dependent launch is enabled on SM90+
# by the op itself and is part of the measured launch.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(8, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.paired_rms_norm_vllm_triton",
            function_name="profile_paired_rms_norm_vllm_triton",
        ),
        table_name=KIND,
        args_schema=PairedRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused_pre_fc_norms_split Triton op.",
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/kernels/triton/fused_pre_fc_norms.py",
        ),
    )
)

__all__ = ["KIND", "PairedRmsNormArgs"]
