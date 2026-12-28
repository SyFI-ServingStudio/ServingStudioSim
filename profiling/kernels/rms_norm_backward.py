"""RMSNorm backward (``rms_norm_backward``), a training kernel.

Reads output_grad[m, hidden], the forward input[m, hidden], weight[hidden] and the
saved rstd[m]; writes input_grad[m, hidden] and the weight gradient[hidden], a
reduction over the m tokens. Wire string and fields match Rust
``simulator/engine/src/timing/kernels/rms_norm_backward.rs``; the fields are the forward
``rms_norm`` schema.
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

KIND = "rms_norm_backward"


@dataclass(frozen=True)
class RmsNormBackwardArgs(KernelArgs):
    m: int = arg(unit="tokens", doc="Tokens in the batch.")
    hidden: int = arg(unit="elements", doc="Features normalized per token.")
    dtype: DType = arg(doc="Element type of the input, weight and gradients.")


DOC = KernelDoc(
    title="RMSNorm backward",
    summary="Turn an RMSNorm's output gradient into its input gradient and weight gradient.",
    description=(
        "The backward of y = x · rstd · w. The input gradient is a per-token "
        "computation over the hidden features; the weight gradient sums x · rstd · dy "
        "over all m tokens, so it needs a cross-block reduction. TorchTitan's "
        "nn.RMSNorm runs PyTorch's fused CUDA RMSNorm (aten._fused_rms_norm) and its "
        "backward aten._fused_rms_norm_backward; Transformer Engine's rmsnorm_bwd "
        "computes the same two outputs."
    ),
    category="Normalization",
    subcategory="RMSNorm",
    formula=(
        "dx = rstd · (w·dy - x · rstd² · mean(x · w·dy))",
        "dw = Σ_tokens dy · x · rstd",
        "GB/s = ((3·m·hidden + 2·hidden) · bytes per element + 4·m) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} Every launch of the call is summed (kernel_name=None).",
    caveats=(
        "Inputs are random normal tensors; rstd comes from the forward on the same input.",
        "The weight gradient is written in the weight's dtype, not accumulated into fp32.",
        "TFLOPS is not meaningful here and is reported as 0.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        # No capability rule: PyTorch's fused RMSNorm kernels are built for every CUDA arch.
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16, DType.FP32})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.rms_norm_backward",
            function_name="profile_rms_norm_backward_torch",
        ),
        table_name=KIND,
        args_schema=RmsNormBackwardArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "torch.ops.aten._fused_rms_norm_backward with both outputs, the call the "
                "autograd of torch.nn.functional.rms_norm makes on CUDA."
            ),
            url="https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/layer_norm_kernel.cu",
        ),
    )
)

__all__ = ["KIND"]
