"""The mHC post alone.

Wire string: ``"mhc_post"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/mhc_post.rs``.

One launch: the finished sub-layer's output is mixed into the residual streams,
``streamⱼ ← postⱼ · x + Σᵢ combᵢⱼ · streamᵢ``. Engines run it alone where the next
pre does not fuse with it: before an Engram layer's hook and after the last layer.

``mhc_fused_post_pre_rms_norm`` and ``mega_mhc`` include the next pre;
``hc_combine`` is the gated (not comb-matrix) combine.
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

KIND = "mhc_post"

DOC = KernelDoc(
    title="mHC post",
    summary=(
        "Mix a sub-layer's output into the mHC residual streams with the post gates and the comb "
        "matrix."
    ),
    description=(
        "The post outside the fused boundary, where no pre follows directly: each new stream is "
        "the post gate times the sub-layer output plus the comb-weighted sum of the old streams. "
        "One launch, bf16 streams, fp32 mixes."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=("streamⱼ ← postⱼ · x + Σᵢ combᵢⱼ · streamᵢ",),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} One launch. The output is checked against a Torch "
        "transcription before timing."
    ),
    caveats=(
        "GB/s counts x, the streams and the mixes read and the streams written once.",
        "Timed after reads have cleared L2, like every CUPTI row. This launch depends on that "
        "state more than most: right after the kernels that wrote its inputs a small batch is "
        "faster (Timer.cupti with clear_l2=False), and a large batch is slower when L2 holds "
        "lines not yet written back.",
    ),
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="tile_kernels",
        # TileKernels JIT-compiles its TileLang kernels for the device; no
        # capability gate in tile_kernels.mhc.post_kernel (CUDA path).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_unfused_tile_kernels",
            function_name="profile_mhc_post_tile_kernels",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="deepinfer_env",
        doc=BackendDoc(
            summary="TileKernels mhc_post_fwd, as DeepInfer's HCLayerMixin.hc_post calls it.",
            url="https://github.com/deepseek-ai/TileKernels",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_tilelang",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_post_vllm_tilelang",
            function_name="profile_mhc_post_vllm_tilelang",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's mhc_post_tilelang (what MHCPostOp dispatches to on NVIDIA GPUs).",
            url="https://github.com/vllm-project/vllm",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_auto",
        # Triton or TileLang by row count, both compiled for the device.
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.mhc_sglang",
            function_name="profile_mhc_post_sglang_auto",
        ),
        table_name=KIND,
        args_schema=MhcRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's post for a model that takes the pre mixes from the previous "
                "sub-layer: the split-hidden Triton kernel up to 384 rows on Blackwell, else "
                "the TileLang one."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
    )
)

__all__ = ["KIND"]
