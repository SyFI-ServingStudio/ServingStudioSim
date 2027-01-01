"""RMSNorm kernel kind.

All Python-side per-kernel knowledge for ``rms_norm`` lives here: the wire
string ``KIND``, the ``RmsNormArgs`` schema, and the ``register(...)`` call that
wires this kernel into ``profiling.db.registry``.

Wire string: ``"rms_norm"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/rms_norm.rs`` and the Python facade stem used by
``profiling.facade`` to generate ``get_rms_norm_times`` /
``count_missing_rms_norm``.

Importing this module has a side effect: it appends a ``KernelProfilerSpec``
row to the registry. The runner module ``profiling.runners.norm.flashinfer`` is
referenced lazily via ``RunnerRef`` so the main process never eager-imports
torch/cuda/flashinfer.

Shape split (see L1 design §8.1): static config is ``(hidden, dtype)``; the
token count ``m`` is the runtime sweep axis (``Cache1DLinear``).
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

KIND: str = "rms_norm"


@dataclass(frozen=True)
class RmsNormArgs(KernelArgs):
    m: int = arg(unit="tokens", doc="Tokens in the batch.")
    hidden: int = arg(unit="elements", doc="Features normalized per token.")
    dtype: DType = arg(doc="Element type of the input and weight.")


DOC = KernelDoc(
    title="RMSNorm",
    summary=(
        "Normalize each token's hidden vector by its root mean square and scale it by a weight."
    ),
    description=(
        "RMSNorm on its own, without the residual add that residual_rms_norm "
        "fuses in. Models use it wherever a tensor is normalized alone, for "
        "example before the attention projections. The input has m token rows "
        "of hidden features; input and weight are random normal. ε is 1e-6 "
        "for flashinfer, sglang_cuda, sglang_jit and vllm_gemma_native, 1e-5 for vllm_cuda, 1e-12 for "
        "sglang_triton."
    ),
    category="Normalization",
    subcategory="RMSNorm",
    formula=(
        "y = x / √(mean(x²) + ε) · weight, per token",
        "flashinfer: TFLOPS = 5·m·hidden / time; GB/s = 2·m·hidden·bytes per element / time",
        "vllm_cuda: TFLOPS = (4·m·hidden + 2·m) / time; "
        "GB/s = (2·m·hidden + hidden)·bytes per element / time",
        "vllm_gemma_native: y = x / √(mean(x²) + ε) · (1 + weight); same TFLOPS and GB/s "
        "counts as vllm_cuda",
        "sglang_triton: counts as vllm_cuda, with a 4-byte weight; sglang_cuda and sglang_jit: GB/s as "
        "vllm_cuda, "
        "no TFLOPS",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} flashinfer, vllm_cuda and sglang_triton count only their norm kernel "
        "(RMSNormKernel, rms_norm_kernel, fused_rmsnorm_kernel); vllm_gemma_native, "
        "sglang_cuda and sglang_jit count every launch of the call. All but flashinfer check one output against a "
        "PyTorch RMSNorm before timing."
    ),
    caveats=(
        "vllm_gemma_native is launch-bound below the 32-row grid start: at hidden 2560 "
        "the cache over-predicts 1 to 24 rows by up to 1.27x (about 5 µs a call) on B200.",
        "The backends count work differently: flashinfer's GB/s leaves out the "
        "weight read and its TFLOPS assumes 5 operations per element; vllm_cuda "
        "counts the weight read and 4 operations per element plus 2 per row.",
        "143 B200 rows of vllm_cuda that deployments read keep the times of an earlier timer. "
        "95 pairs of an old and a new time in the same ranges of duration differ by at most "
        "2.7% in a range's median; the largest single difference is 10%.",
    ),
    # No separate PyTorch reference implementation exists for this kind.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer",
        # Norms stay 16-bit even in an fp8 run (activation precision).
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.flashinfer",
            function_name="profile_rms_norm",
        ),
        table_name=KIND,
        args_schema=RmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="FlashInfer's norm.rmsnorm.",
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/norm/__init__.py",
        ),
    )
)

# vLLM's own CUDA op (``RMSNorm.forward_cuda`` without residual), run in the
# pinned vLLM image; ``csrc/layernorm_kernels.cu`` is identical in the fork.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        # No capability rule: a generic vLLM CUDA kernel built for every arch vLLM ships.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.rms_norm_vllm_cuda",
            function_name="profile_rms_norm_vllm_cuda",
        ),
        table_name=KIND,
        args_schema=RmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's rms_norm CUDA op, as RMSNorm.forward_cuda launches it without a residual."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/layernorm_kernels.cu",
        ),
    )
)

# vLLM's GemmaRMSNorm (``x · (1 + w)``) without Inductor: forward_cuda falls back to
# forward_native, whose fp32 ``1 + weight`` makes the vllm_c and oink ``rms_norm``
# providers decline, so the native PyTorch body runs as about ten eager launches.
# Only the stored weight's meaning differs from the other backends.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_gemma_native",
        # Eager PyTorch elementwise and reduction kernels: no capability rule.
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.rms_norm_vllm_gemma_native",
            function_name="profile_rms_norm_vllm_gemma_native",
        ),
        table_name=KIND,
        args_schema=RmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's GemmaRMSNorm.forward_native run eagerly: the vllm.ir rms_norm "
                "native implementation with an fp32 1 + weight."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/layernorm.py",
        ),
    )
)

# SGLang's Triton norm of contiguous rows, in place, in SGLang's Ergo image.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_triton",
        # Triton compiles for the GPU it runs on: no capability rule.
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.rms_norm_sglang_triton",
            function_name="profile_rms_norm_sglang_triton",
        ),
        table_name=KIND,
        args_schema=RmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_ergo_env",
        doc=BackendDoc(
            summary="SGLang's Triton fused_rmsnorm of contiguous rows, in place and without a residual.",
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/layernorm/fused_rmsnorm.py",
        ),
    )
)

# SGLang's RMSNorm without a residual on every GPU but SM10x, where it compiles another kernel.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_cuda",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.rms_norm_sglang_cuda",
            function_name="profile_rms_norm_sglang_cuda",
        ),
        table_name=KIND,
        args_schema=RmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary="FlashInfer's RMSNorm as built into SGLang's sgl_kernel library.",
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/layernorm.py",
        ),
    )
)

# SGLang's own RMSNorm on SM10x, compiled for the row width, in SGLang's Hy4.1-flash image.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_jit",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.rms_norm_sglang_jit",
            function_name="profile_rms_norm_sglang_jit",
        ),
        table_name=KIND,
        args_schema=RmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary="SGLang's RMSNorm compiled for its row width, as RMSNorm.forward_cuda calls it on SM10x.",
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/layernorm/norm.py",
        ),
    )
)
