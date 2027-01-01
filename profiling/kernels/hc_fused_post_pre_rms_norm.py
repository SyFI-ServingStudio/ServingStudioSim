"""One block boundary of a gated hyper-connection residual.

``mhc_fused_post_pre_rms_norm`` is the boundary of a residual whose streams a Sinkhorn matrix
mixes; here each stream has gates only. ``hc_combine`` is the post alone.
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

KIND = "hc_fused_post_pre_rms_norm"


@dataclass(frozen=True)
class HcFusedPostPreRmsNormArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Token rows.")
    hidden_size: int = arg(unit="elements", doc="Features in each residual stream.")
    hc_mult: int = arg(unit="streams", doc="Parallel residual streams per token.")
    fused_post: bool = arg(
        doc="Whether the call first finishes the previous block: the RMSNorm of its output and "
        "its gated add into the streams. Without it the streams are read as they are."
    )
    hidden_dtype: DType = arg(doc="Element type of the streams, block output and block input.")


DOC = KernelDoc(
    title="Gated HC post + pre + RMSNorm",
    summary=(
        "Between two blocks: add the finished block's normalized output into every residual "
        "stream, then gate the streams into the next block's normalized input."
    ),
    description=(
        "A gated hyper-connection residual keeps hc_mult streams per token. Each stream has one "
        "pre gate and one post gate, sigmoids of the dot products of the RMS-normalized streams "
        "with 2·hc_mult learned fp32 rows. The row covers the whole boundary at every token "
        "count, in as many launches as the engine uses there. The first block has no previous "
        "one, and where another module changes the streams between two blocks the post runs "
        "alone (hc_combine): both are fused_post = false. Inputs are seeded random."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "with fused_post: s_j ← s_j + post_j · RMSNorm(block)",
        "mix = [s_1 … s_n] · fnᵀ / √(mean(s²) + ε); pre = σ(a₀·mix_pre + b_pre) + ε; "
        "next post = 2·σ(a₁·mix_post + b_post) + ε",
        "input = RMSNorm(Σ_j pre_j · s_j)",
        "bytes = num_tokens · k · (2·(hc_mult + 1)·hidden_size + 4·hc_mult) "
        "+ 8·hc_mult²·hidden_size, k = 2 with fused_post, else 1",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Every launch of the boundary counts. The streams, the block input and "
        "the gates are compared with a PyTorch transcription before timing."
    ),
    caveats=(
        "GB/s counts the streams, the block output, the gates and fn read and the streams, "
        "block input and gates written once; the second read of the streams is not counted.",
    ),
    reference=None,
)


# SM90 has other kernels for this call, which the engine turns on with arguments the runner
# does not pass (``hy4_ihc_single_pass_supported``, ``hy4_ihc_cluster_supported``).
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_auto",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(10, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.hc_gated_sglang",
            function_name="profile_hc_fused_post_pre_rms_norm_sglang_auto",
        ),
        table_name=KIND,
        args_schema=HcFusedPostPreRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary=(
                "SGLang's hy4_ihc_post_pre_norm: one cluster kernel for few rows, else a Triton "
                "and a CUDA stage, with the output RMSNorm inside below 64 rows and before it "
                "above."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/layernorm/hy4_ihc.py",
        ),
    )
)

__all__ = ["KIND", "HcFusedPostPreRmsNormArgs"]
