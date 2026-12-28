"""Linear-layer weight gradient (``gemm_wgrad``), a training kernel.

``weight_grad[n, k] (fp32) += output_grad[m, n]ᵀ · input[m, k]``: the token count m
is the reduction dimension and the bf16 product accumulates into an fp32 main
gradient (beta = 1), as Megatron-LM's gradient-accumulation fusion does. Wire
string and fields match Rust ``simulator/engine/src/timing/kernels/gemm_wgrad.rs``.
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

KIND = "gemm_wgrad"


@dataclass(frozen=True)
class GemmWgradArgs(KernelArgs):
    m: int = arg(unit="tokens", doc="Token rows, the reduction dimension here.")
    n: int = arg(unit="elements", doc="Forward output features (weight rows).")
    k: int = arg(unit="elements", doc="Forward input features (weight columns).")
    dtype: DType = arg(
        doc="Element type of output_grad and input; the gradient accumulates in fp32."
    )


DOC = KernelDoc(
    title="Linear weight gradient (wgrad)",
    summary="The backward GEMM that accumulates a linear layer's weight gradient in fp32.",
    description=(
        "The second GEMM of a linear layer's backward multiplies the transposed output "
        "gradient [m, n] by the forward input [m, k] and adds the [n, k] result into "
        "an fp32 main gradient. Megatron-LM does this with gradient-accumulation "
        "fusion: Transformer Engine's Linear backward calls cuBLASLt with layout NT, "
        "accumulate=True and an fp32 output. m, the tokens, is the reduction "
        "dimension, so the output size does not depend on it."
    ),
    category="GEMM",
    formula=(
        "weight_grad[n, k] += output_grad[m, n]ᵀ · input[m, k]   (fp32)",
        "TFLOPS = 2·m·n·k / time",
        "GB/s = [(m·n + m·k) · bytes per element + 2 · 4·n·k] / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} Overlapping launches count once, by the time the GPU is "
        "busy, because Blackwell cuBLAS can split one GEMM into concurrent kernels."
    ),
    caveats=(
        "Inputs are random normal tensors.",
        "GB/s counts the fp32 gradient read and written once each (beta = 1).",
    ),
    # torch.addmm is the measured call; the runner checks a block of it against a CPU product.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_cublas",
        # No capability rule: torch.addmm/cuBLAS runs on any CUDA GPU.
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.gemm_wgrad",
            function_name="profile_gemm_wgrad_torch_cublas",
        ),
        table_name=KIND,
        args_schema=GemmWgradArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "torch.addmm(main_grad, output_grad.t(), input, out_dtype=float32, "
                "out=main_grad): one cuBLAS GEMM with bf16 operands accumulating into the "
                "fp32 main gradient in place, the call Transformer Engine's Linear backward "
                "makes with fuse_wgrad_accumulation."
            ),
            url="https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/module/linear.py",
        ),
    )
)

__all__ = ["KIND"]
