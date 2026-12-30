"""The mHC post alone, reading the sub-layer's output as separate addends.

Wire string: ``"mhc_sum_post"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/mhc_sum_post.rs``.

``mhc_post`` for a sub-layer whose output is not added up yet (routed and shared
experts): the post of ``mhc_fused_sum_post_pre_rms_norm`` where no pre follows.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)
from profiling.kernels.mhc_fused_sum_post_pre_rms_norm import MhcFusedSumArgs

KIND = "mhc_sum_post"

DOC = KernelDoc(
    title="Partial-output sum and mHC post",
    summary="Sum a sub-layer's partial outputs and mix the result into the mHC residual streams.",
    description=(
        "The post outside the fused boundary for a sub-layer output that is still separate "
        "tensors: the kernel adds the num_partials partial outputs and, when shared_addend is "
        "set, the shared expert's output while it writes the streams. One launch, bf16 streams, "
        "fp32 mixes."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "x = bf16(bf16(Σₚ partialₚ) + shared)",
        "streamⱼ ← postⱼ · x + Σᵢ combᵢⱼ · streamᵢ",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} One launch. The output is checked bit for bit against a bf16 add "
        "followed by vLLM's mhc_post_tilelang before timing."
    ),
    caveats=(
        "GB/s counts the addends, the streams and the mixes read and the streams written once.",
    ),
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_tilelang_post_addend",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_post_vllm_tilelang",
            function_name="profile_mhc_sum_post_vllm_tilelang_post_addend",
        ),
        table_name=KIND,
        args_schema=MhcFusedSumArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's mhc_post_tilelang with a second block-output input (vendored "
                "mhc_post2_tilelang). Only num_partials = 1 with shared_addend. Not a vLLM path: "
                "vLLM adds first, then launches mhc_post_tilelang."
            ),
        ),
    )
)

__all__ = ["KIND"]
