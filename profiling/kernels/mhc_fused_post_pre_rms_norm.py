"""Fused mHC post/pre block with fused RMSNorm."""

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

KIND = "mhc_fused_post_pre_rms_norm"

DOC = KernelDoc(
    title="mHC post-block, pre-block and RMSNorm",
    summary=(
        "Mix a block's output into the mHC residual streams, then compute the "
        "next block's mixing weights and normalized input, in one call."
    ),
    description=(
        "Between consecutive blocks, vLLM fuses two mHC steps into one TileLang"
        " call. The post step mixes the finished block's output x into the "
        "residual streams with the previous post and comb weights; the pre step"
        " then derives new mixing weights from the updated streams and forms "
        "the next block's RMS-normalized input. TileLang compiles the call for "
        "each hidden_size and hc_mult; the measurement uses random activations. "
        "The deepgemm_mega backend does the same per-token work in one persistent "
        "DeepGEMM launch, but collapses the streams with the pre mix carried from "
        'the previous block ("shifted") and returns this call\'s pre mix for the '
        "next block. The deepgemm_mega_nonshifted backend is the same DeepGEMM "
        "launch without the shift: it collapses the streams with this call's own "
        "pre mix, as vllm_tilelang does, so it has to read the updated streams "
        "back once the mixes are known. The cuda_one_launch backend is an "
        "in-repo CUDA kernel with the same non-shifted math in one launch of "
        "16-CTA clusters: each CTA owns 256 hidden columns, and two cluster "
        "barriers per token tile separate the column-split GEMM, the gates "
        "(the partial mixes gathered over distributed shared memory) and the "
        "collapse."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "streamⱼ ← Σᵢ combᵢⱼ · streamᵢ + postⱼ · x",
        "then the mhc_pre_rms_norm computation on the updated streams: new (post, comb, input)",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} "
        "Three warm-up calls run first, and every launch of the call is "
        "counted. The outputs are checked against a PyTorch implementation "
        "before timing."
    ),
    caveats=(
        "The runner uses ε = 1e-6; another ε runs the same launches.",
        "deepgemm_mega picks its K-split count from num_tokens (40, 27, 20, then "
        "16 splits), and the time steps at each switch and at each extra wave of "
        "the 16-split launch. Its rows report no GB/s.",
        "deepgemm_mega_nonshifted also picks its K-split count from num_tokens "
        "and steps at each switch and wave. Its GB/s counts one pass over the "
        "call's tensors plus the second read of the updated streams; the K-split "
        "partials are left out. SSEngine runs it and vLLM does not, so it is measured "
        "at the DeepGEMM revision SSEngine pins (e1f418c2a4f2), not at vLLM's.",
        "cuda_one_launch is built for hidden 4096 and hc_mult 4. It runs as many "
        "clusters as fit (at most ceil(num_tokens / TM)), with token tiles of TM = "
        "ceil(num_tokens / clusters) capped at 16 up to 96 tokens and at 32 above "
        "(two builds), so the time steps where TM or the cluster count changes. Its "
        "pre GEMM multiplies the bf16 updated streams by fn split into bf16 hi and "
        "lo parts (about 16 mantissa bits of fn). Launched without programmatic "
        "dependent launch. No vLLM model dispatches it.",
        "The previous post and comb weights come from the pre step on the same random streams.",
        "TFLOPS is not computed. vllm_tilelang GB/s counts the HBM traffic of the "
        "launches the call issues: the layer output, streams, previous mixes and "
        "weights read and the updated streams, next mixes and next block input "
        "written, plus, above 16 tokens, where the call is three launches (post, "
        "prenorm GEMM, pre big-fuse), two more reads of the updated streams.",
    ),
    # The check composes PyTorch post-mix and pre-mix; no separate whole-call reference exists.
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_tilelang",
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_fused_post_pre_rms_norm_vllm_tilelang",
            function_name="profile_mhc_fused_post_pre_rms_norm_vllm_tilelang",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's mhc_fused_post_pre_tilelang with the RMSNorm fused in.",
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/mhc/tilelang.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_mega",
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_fused_post_pre_rms_norm_deepgemm_mega",
            function_name="profile_mhc_fused_post_pre_rms_norm_deepgemm_mega",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # vLLM's is_mega_mhc_supported(): DeepGEMM's mega_mhc on
        # is_device_capability_family(100), the SM10x family.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "One DeepGEMM mega_mhc launch (shifted post, TF32 pre GEMM, "
                "Sinkhorn mixes, collapse and RMSNorm), as vLLM's "
                "mhc_shifted_post_pre_deep_gemm calls it."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_mega_nonshifted",
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_fused_post_pre_rms_norm_deepgemm_mega_nonshifted",
            function_name="profile_mhc_fused_post_pre_rms_norm_deepgemm_mega_nonshifted",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # The same sm100_mega_mhc_impl as deepgemm_mega ("This kernel only
        # supports sm_100f"); vLLM gates it on is_device_capability_family(100).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        subprocess_env="vllm_deepgemm_e1f418c2_env",
        doc=BackendDoc(
            summary=(
                "One DeepGEMM mega_mhc launch without the shifted collapse (post, "
                "TF32 pre GEMM, Sinkhorn mixes, collapse with this call's pre mix "
                "and RMSNorm), the same math as vllm_tilelang. Eight stored B200 rows "
                "timed again in this image agree within 1.1% from 1729 tokens up and "
                "read 3-5% (under 1 us) higher at 576 tokens and fewer."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cuda_one_launch",
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_one_launch_cuda",
            function_name="profile_mhc_fused_post_pre_rms_norm_cuda_one_launch",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # Thread-block clusters of 16 (non-portable size), DSMEM and mma.sync
        # BF16, built for sm_100a (csrc/mhc_one_launch_{small,large}.cu).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "One CUDA launch of 16-CTA clusters (csrc/mhc_one_launch_*.cu): post "
                "mix and the pre GEMM (BF16 tensor "
                "cores, fn as bf16 hi + lo) on each CTA's 256 columns, partial mixes "
                "gathered over DSMEM, gates and Sinkhorn overlapped with the collapse, "
                "then RMSNorm; the math of vllm_tilelang."
            ),
        ),
    )
)

__all__ = ["KIND"]
