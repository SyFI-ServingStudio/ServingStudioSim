"""The mHC post, the next combine and its RMSNorm: the seam between two sub-layers.

Wire string: ``"mhc_post_combine_rms_norm"``.

A model that takes its pre mixes from the previous sub-layer already has them when a
sub-layer ends, so its engine can update the streams and build the next sub-layer's input
together. The next mixes are not part of it: they are a separate call
(``mhc_mix_stats_sinkhorn``). ``mhc_fused_post_pre_rms_norm`` computes them too, for models that
derive the pre mixes from the updated streams.

SGLang (``_post_fusion`` and ``combine``, ``srt/models/deepseek_v4_mhc.py``) crosses the seam in
one launch up to 1,024 rows and from 4,096 rows, and in two between them: ``mhc_post``, then
``mhc_combine_rms_norm``. A row is the whole seam at every row count, so a caller needs no
threshold.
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

KIND = "mhc_post_combine_rms_norm"

DOC = KernelDoc(
    title="mHC post + next combine + RMSNorm",
    summary=(
        "Mix a sub-layer's output into the residual streams, then sum the new streams and "
        "RMS-normalize them into the next sub-layer's input."
    ),
    description=(
        "The seam between two sub-layers when the next pre mixes are already known. Each new "
        "stream is the post gate times the sub-layer output plus the comb-weighted sum of the old "
        "streams; the next input is the RMSNorm of the pre-weighted sum of the new streams. The "
        "inputs are random bf16 rows and streams, fp32 mixes and a bf16 norm weight."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "streamⱼ ← postⱼ · x + Σᵢ combᵢⱼ · streamᵢ; input = RMSNorm(Σⱼ preⱼ · streamⱼ) · w",
        "GB/s = 2 · num_tokens · (2 · hc_mult + 2) · hidden_size / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Every launch of the seam counts, one or two by row count. Both outputs "
        "are checked against an fp32 PyTorch reference."
    ),
    caveats=(
        "GB/s counts x and the streams read once, and the new streams and the input written "
        "once, also where two launches read the new streams again.",
        "The engine fuses the seam for hc_mult 4 and hidden_size 5120 only.",
    ),
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_auto",
        # CUDA, Triton or TileLang by row count, all compiled for the device.
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_sglang",
            function_name="profile_mhc_post_combine_rms_norm_sglang_auto",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's own dispatch of the seam: one CUDA launch on Blackwell up to 1,024 "
                "rows and from 4,096 rows, else its post and combine."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
    )
)

__all__ = ["KIND"]
