"""Sandwich gated residual-update RMSNorm kernel kind.

Models a fused sublayer-boundary Triton kernel that:
1. Optionally RMS-normalizes a shared-expert tensor and adds it to ``branch``;
2. Applies a post-sublayer RMSNorm to ``branch`` in fp32;
3. Updates the residual stream with per-channel gated coefficients
   (``residual_out = branch_coef * branch + residual_coef * residual``);
4. Applies the next sublayer's pre-RMSNorm to ``residual_out`` and casts to
   ``dtype``.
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

KIND: str = "sandwich_gated_residual_rms_norm"


@dataclass(frozen=True)
class SandwichGatedResidualRmsNormArgs(KernelArgs):
    m: int = arg(
        unit="tokens",
        doc="Token rows processed together (typically cdiv(T, TP) under sequence parallelism).",
    )
    hidden: int = arg(unit="elements", doc="Hidden width of each row.")
    dtype: DType = arg(
        doc="Element type of branch, optional shared input, and next_input."
    )
    residual_dtype: DType = arg(
        doc="Element type of the residual stream read and written by the kernel."
    )
    has_shared: bool = arg(
        doc=(
            "Whether a separate shared-expert tensor is RMS-normalized and added "
            "into branch before the post-RMSNorm."
        )
    )


DOC = KernelDoc(
    title="Sandwich gated residual RMSNorm",
    summary=(
        "Post-RMSNorm a branch (optionally adding a normalized shared tensor), "
        "apply a per-channel gated residual update, and pre-RMSNorm for the next "
        "sublayer in one launch."
    ),
    description=(
        "At each transformer sublayer boundary, one fused Triton launch (one "
        "program per token row, fp32 reduction math) optionally RMS-normalizes "
        "a shared-expert branch and adds it into the sublayer output, applies "
        "the post-sublayer RMSNorm, combines the normalized branch with the "
        "fp32 residual stream using per-channel branch and residual "
        "coefficients, writes the updated residual stream, and applies the "
        "following sublayer's pre-RMSNorm to emit the next projection input."
    ),
    category="Normalization",
    subcategory="RMSNorm",
    formula=(
        "if has_shared: b = bf16(branch + bf16(RMSNorm(shared, shared_scale, ε)))",
        "b_post = RMSNorm(b, post_weight, ε) in fp32, with ε = 1e-12",
        "residual_out = branch_coef · b_post + residual_coef · residual",
        "next_input = cast_dtype(RMSNorm(residual_out, next_weight, ε))",
        "GB/s = [m·hidden·((3 if has_shared else 2)·b + 2·r) + (5 if has_shared else 4)·4·hidden] / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} One Triton launch per call (kernel_name=None); three "
        "warm-up calls run first. Before timing, residual_out and next_input "
        "are checked against an independent PyTorch fp32 reference."
    ),
    caveats=(
        "vllm_triton hardcodes bf16 rounding in its optional shared-branch path "
        "and stores the residual stream directly in fp32, so it only supports "
        "dtype=bf16 and residual_dtype=fp32.",
        "Per-channel weights and gating coefficients (post_weight, branch_coef, "
        "residual_coef, next_weight, and optional shared_scale) are fp32 vectors "
        "of length hidden.",
    ),
    reference="profiling.runners.norm.sandwich_gated_residual_rms_norm_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.sandwich_gated_residual_rms_norm_vllm_triton",
            function_name="profile_sandwich_gated_residual_rms_norm_vllm_triton",
        ),
        table_name=KIND,
        args_schema=SandwichGatedResidualRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # Source evidence: _residual_norm_kernel is a portable Triton kernel
        # (plain loads, reductions, stores; no SM gate). Its HAS_SHARED path
        # hardcodes .to(tl.bfloat16) and residual_out is stored as fp32 without
        # casting, so compute dtype is bf16 only.
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        subprocess_env="vllm_ergo_env",
        doc=BackendDoc(
            summary=(
                "vLLM's fused Triton _residual_norm_kernel (one program per row, "
                "num_warps=16, fp32 residual math)."
            ),
            url=None,
        ),
    )
)

__all__ = ["KIND", "SandwichGatedResidualRmsNormArgs"]
