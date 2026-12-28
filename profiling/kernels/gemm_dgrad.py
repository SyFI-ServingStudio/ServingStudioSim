"""Linear-layer input gradient (``gemm_dgrad``), a training kernel.

``input_grad[m, k] = output_grad[m, n] · weight[n, k]``: both operands row-major,
so the multiply is NN, a different cuBLAS layout than the forward ``single_gemm``
(NT for ``F.linear``). Wire string and fields match Rust
``simulator/engine/src/timing/kernels/gemm_dgrad.rs``.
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

KIND = "gemm_dgrad"


@dataclass(frozen=True)
class GemmDgradArgs(KernelArgs):
    m: int = arg(unit="tokens", doc="Token rows: the forward activation's m.")
    n: int = arg(
        unit="elements", doc="Forward output features (weight rows), the reduction dimension here."
    )
    k: int = arg(
        unit="elements", doc="Forward input features (weight columns), the output width here."
    )
    dtype: DType = arg(doc="Element type of output_grad, weight and input_grad.")


DOC = KernelDoc(
    title="Linear input gradient (dgrad)",
    summary=(
        "The backward GEMM that turns a linear layer's output gradient into its input gradient."
    ),
    description=(
        "Every linear layer's backward runs two GEMMs. This one, dgrad, multiplies the "
        "output gradient [m, n] by the weight [n, k] as stored, with no transpose: "
        "Transformer Engine's Linear backward calls cuBLASLt with layout NN, and a "
        "plain PyTorch nn.Linear backward computes grad_output.mm(weight). m is the "
        "tokens; n and k are the forward layer's output and input widths."
    ),
    category="GEMM",
    formula=(
        "input_grad[m, k] = output_grad[m, n] · weight[n, k]",
        "TFLOPS = 2·m·n·k / time",
        "GB/s = (m·n + n·k + m·k) · bytes per element / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} Overlapping launches count once, by the time the GPU is "
        "busy, because Blackwell cuBLAS can split one GEMM into concurrent kernels."
    ),
    caveats=("Inputs are random normal tensors.",),
    # torch.mm is the measured call; the runner checks a block of it against a CPU product.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_cublas",
        # No capability rule: torch.mm/cuBLAS runs on any CUDA GPU.
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.gemm_dgrad",
            function_name="profile_gemm_dgrad_torch_cublas",
        ),
        table_name=KIND,
        args_schema=GemmDgradArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "torch.mm(output_grad, weight) on row-major operands: the cuBLAS NN GEMM "
                "PyTorch's linear backward runs, and the same cuBLAS layout Transformer "
                "Engine's Linear backward requests."
            ),
            url=(
                "https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/"
                "module/linear.py"
            ),
        ),
    )
)

__all__ = ["KIND"]
