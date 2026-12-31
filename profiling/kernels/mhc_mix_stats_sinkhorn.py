"""The three sets of mHC mixes alone: projection, RMS scale and Sinkhorn.

Wire string: ``"mhc_mix_stats_sinkhorn"``.

SGLang computes a sub-layer's pre, post and comb mixes with ``hc_mix_stats_sinkhorn``, two
Triton launches, and applies them later in other kernels (``mhc_post_combine_rms_norm``,
``mhc_post``, ``mhc_combine_rms_norm``). On SM100 and SM90 it can replace the projection with a
DeepGEMM one from 32 rows on (``_mix_stats_impl``, ``srt/models/deepseek_v4_mhc.py``); this
backend is the Triton one, which every other GPU runs at every row count.

``mhc_pre_rms_norm`` also sums the streams and normalizes, in one call.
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

KIND = "mhc_mix_stats_sinkhorn"


@dataclass(frozen=True)
class MhcMixStatsSinkhornArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Token rows.")
    hidden_size: int = arg(unit="elements", doc="Features in each residual stream.")
    hc_mult: int = arg(unit="streams", doc="Parallel residual streams per token.")
    sinkhorn_iters: int = arg(
        unit="iterations", doc="Sinkhorn normalization rounds (model config)."
    )
    hidden_dtype: DType = arg(doc="Element type of the residual streams.")


DOC = KernelDoc(
    title="mHC mixes",
    summary=(
        "Project a token's residual streams to the mHC mixing logits and turn them into the pre, "
        "post and comb mixes."
    ),
    description=(
        "The streams, hc_mult · hidden_size wide, are projected by an fp32 weight with "
        "hc_mult · (hc_mult + 2) rows. The result is scaled by the inverse RMS of the streams and "
        "split into pre and post gates and a comb matrix, which Sinkhorn rounds normalize. Two "
        "launches: a projection split along the input width, then the reduction with Sinkhorn. "
        "The inputs are random bf16 streams and fp32 weights."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "mixes = x · fnᵀ / √(mean(x²) + ε); pre, post = σ(s · mixes + b); comb = Sinkhorn(·)",
        "GB/s = hc_mult · hidden_size · (2 · num_tokens + 4 · hc_mult · (hc_mult + 2)) / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Both launches count. The mixes are checked against an fp32 PyTorch "
        "projection and SGLang's separate Sinkhorn kernel."
    ),
    caveats=(
        "Times the call alone. An engine that issues it on a second stream beside the "
        "sub-layer overlaps it with other kernels.",
    ),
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
            function_name="profile_mhc_mix_stats_sinkhorn_sglang_triton",
        ),
        table_name=KIND,
        args_schema=MhcMixStatsSinkhornArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary="SGLang's hc_mix_stats_sinkhorn (Triton).",
            url="https://github.com/sgl-project/sglang",
        ),
    )
)

__all__ = ["KIND", "MhcMixStatsSinkhornArgs"]
