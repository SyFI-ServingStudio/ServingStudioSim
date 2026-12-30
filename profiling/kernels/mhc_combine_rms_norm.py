"""The mHC combine and the RMSNorm of the next sub-layer's input.

Wire string: ``"mhc_combine_rms_norm"``.

``y = RMSNorm(Σₖ preₖ · streamₖ)`` with pre mixes that were computed earlier. SGLang runs it for
models whose pre mix comes from the previous sub-layer, wherever that sub-layer's post did
not already produce the input: the first layer, and after an Engram layer's gate. See
``mhc_post_combine_rms_norm`` for the seam where it follows a post.

``hc_combine_norm`` is the gated combine, with no pre mixes; ``mhc_pre_rms_norm`` also computes
the mixes.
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
from profiling.kernels.mhc_pre_rms_norm import MhcRmsNormArgs

KIND = "mhc_combine_rms_norm"


DOC = KernelDoc(
    title="mHC combine + RMSNorm",
    summary=(
        "Sum a token's residual streams with the pre mixes and RMS-normalize the result into "
        "the next sub-layer's input."
    ),
    description=(
        "The second half of an mHC pre, for models that take the pre mixes from the previous "
        "sub-layer. The sum is rounded to bf16 before the norm, as the two separate calls do. "
        "Small batches split a row over several CTAs. The inputs are random bf16 streams, fp32 "
        "mixes and a bf16 norm weight."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "input = RMSNorm(Σₖ preₖ · streamₖ) · w",
        "GB/s = 2 · num_tokens · (hc_mult + 1) · hidden_size / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} One launch, or two for sglang_combine_then_rmsnorm. The output is "
        "checked against an fp32 PyTorch reference."
    ),
    caveats=("SGLang's fused kernel exists for hc_mult 4 and hidden_size 5120 only.",),
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_triton",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_sglang",
            function_name="profile_mhc_combine_rms_norm_sglang_triton",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary="SGLang's hc_combine_norm (Triton).",
            url="https://github.com/sgl-project/sglang",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_combine_then_rmsnorm",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_sglang",
            function_name="profile_mhc_combine_rms_norm_sglang_combine_then_rmsnorm",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's mhc_combine, then its RMSNorm module: how the last layer's streams leave "
                "the model."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/deepseek_v4.py",
        ),
    )
)

__all__ = ["KIND"]
