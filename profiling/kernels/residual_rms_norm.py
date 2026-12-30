"""Residual-add RMSNorm kernel kind.

This module owns the ``residual_rms_norm`` wire string, its Args schema, the
multi-launch Torch semantic backend, and the production-aligned fused vLLM CUDA
backend.

Both runners are referenced lazily so importing the registry does not import
Torch, vLLM, or CUDA runtime code.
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

KIND: str = "residual_rms_norm"


@dataclass(frozen=True)
class ResidualRmsNormArgs(KernelArgs):
    m: int = arg(unit="tokens", doc="Tokens in the batch.")
    hidden: int = arg(unit="elements", doc="Hidden size of the model.")
    dtype: DType = arg(doc="Element type of x, residual and weight.")


DOC = KernelDoc(
    title="Residual add + RMSNorm",
    summary=("Add the residual stream, then normalize: the fused step between transformer blocks."),
    description=(
        "Before each attention and MLP block, the model adds the previous block's "
        "output to the residual stream and RMS-normalizes the sum. vLLM fuses both "
        "into one kernel that writes the normalized output over the input and the "
        "new residual over the old one. The torch backend runs the same math as "
        "separate launches."
    ),
    category="Normalization",
    subcategory="RMSNorm",
    formula=(
        "s = x + residual",
        "y = s / √(mean(s²) + ε) · weight, with ε = 1e-5",
        "returns (y, s)",
        "GB/s = (4·m·hidden + hidden) · bytes per element / time",
    ),
    default_metric="memory_bandwidth_gbps",
    caveats=(
        "The reference, which the torch backend times, computes the sum and the RMS "
        "in fp32 and rounds to the input dtype before the weight multiply.",
        "GB/s counts logical traffic: x, residual and weight read, y and s written. "
        "The torch backend's fp32 temporaries are not counted.",
        "vllm_cuda works in place, so it is timed on zero inputs with a weight of "
        "ones: repeated calls then cannot overflow fp16, and the launch and memory "
        "access are unchanged.",
        "52 B200 rows of vllm_cuda that deployments read keep the times of an earlier timer. 69 "
        "pairs of an old and a new time in the same ranges of duration differ by at most 2.2% "
        "in a range's median; the largest single difference is 11%.",
    ),
    method=(
        f"{CUPTI_METHOD} vllm_cuda counts only its fused_add_rms_norm_kernel launch; torch, "
        "vllm_inductor and flashinfer count every launch of the call."
    ),
    reference="profiling.runners.norm.residual_rms_norm_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.residual_rms_norm_torch",
            function_name="profile_residual_rms_norm",
        ),
        table_name=KIND,
        args_schema=ResidualRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(summary="The PyTorch reference, timed as its separate launches."),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        # No capability rule: vLLM's fused_add_rms_norm is a generic CUDA kernel built
        # for every arch vLLM ships.
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.residual_rms_norm_vllm_cuda",
            function_name="profile_residual_rms_norm_vllm_cuda",
        ),
        table_name=KIND,
        args_schema=ResidualRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="vLLM's fused_add_rms_norm CUDA kernel: one in-place launch.",
            url="https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/layernorm_kernels.cu",
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_inductor",
        # Inductor emits a portable Triton reduction; Triton lowers bf16 only on SM80+.
        supports=BackendSupport(compute=frozenset({DType.BF16}), min_compute_capability=(8, 0)),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.residual_rms_norm_vllm_inductor",
            function_name="profile_residual_rms_norm_vllm_inductor",
        ),
        table_name=KIND,
        args_schema=ResidualRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "vLLM's native fused_add_rms_norm compiled by Inductor into one Triton "
                "reduction (the multi_add_rms_norm runner with two addends, sum and "
                "normalized rows stored)."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/ir/ops/layernorm.py",
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer",
        # The default fused_add_rmsnorm path is CuTe-DSL on SM100+; older parts fall
        # back to the CUDA kernel, which this backend name does not describe.
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16}), min_compute_capability=(10, 0)),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.residual_rms_norm_flashinfer",
            function_name="profile_residual_rms_norm_flashinfer",
        ),
        table_name=KIND,
        args_schema=ResidualRmsNormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="FlashInfer's in-place fused_add_rmsnorm, CuTe-DSL path.",
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/norm.py",
        ),
        subprocess_env="vllm_env",
    )
)
