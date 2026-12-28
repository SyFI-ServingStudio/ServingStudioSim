"""MoE expert weight gradient (``grouped_gemm_wgrad``), a training kernel.

For each local expert g, ``weight_grad_g = input_gᵀ · output_grad_g``, where the
reduction dimension is the m_g token rows routed to that expert. One grouped launch
covers every local expert. Wire string and fields match Rust
``simulator/engine/src/timing/kernels/grouped_gemm_wgrad.rs``; the fields are the forward
``grouped_gemm`` schema, with per_group_batches now the inner dimension.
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

KIND = "grouped_gemm_wgrad"


@dataclass(frozen=True)
class GroupedGemmWgradArgs(KernelArgs):
    n: int = arg(unit="elements", doc="Forward output features of each expert weight.")
    k: int = arg(unit="elements", doc="Forward input features of each expert weight.")
    dtype: DType = arg(doc="Element type of the routed input and output gradient.")
    num_local_experts: int = arg(unit="experts", doc="Experts assigned to this GPU.")
    # A tuple so the frozen args stay hashable; stored as JSON text, as grouped_gemm.
    per_group_batches: tuple[int, ...] = arg(
        unit="tokens",
        doc=(
            "Token rows routed to each local expert, in expert order: each expert's reduction "
            "length."
        ),
    )


DOC = KernelDoc(
    title="Grouped GEMM weight gradient",
    summary=(
        "Accumulate every local MoE expert's weight gradient over its routed tokens in one launch."
    ),
    description=(
        "The MoE backward's weight gradient: each local expert multiplies the "
        "transposed input rows routed to it by their output gradient. TorchTitan's "
        "GroupedExperts gets this from the autograd of torch._grouped_mm, which issues "
        "one 2-D × 2-D grouped GEMM whose offsets split the token (reduction) "
        "dimension. The output size is fixed at num_local_experts × k × n; "
        "per_group_batches sets each expert's reduction length."
    ),
    category="MoE",
    subcategory="Expert compute",
    formula=(
        "weight_grad_g[k, n] = input_g[m_g, k]ᵀ · output_grad_g[m_g, n], m_g = "
        "per_group_batches[g]",
        "TFLOPS = 2·Σm_g·n·k / time",
        "GB/s = [Σm_g·(k + n) · bytes per element + 4 · E·k·n] / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} The grouped launch is summed with its helper kernels (kernel_name=None)."
    ),
    caveats=(
        "Inputs are random normal tensors.",
        "The gradient is written in bf16, as TorchTitan's autograd writes it (torch._grouped_mm "
        "rejects an fp32 out_dtype for bf16 operands); the write is out of place, there is no "
        "accumulation into an fp32 main gradient.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        # torch._grouped_mm's CUDA kernels exist for SM90 and SM100
        # (aten/src/ATen/native/cuda/Blas.cpp: _grouped_mm_allowed_device).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_90a", "sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.grouped_gemm_wgrad",
            function_name="profile_grouped_gemm_wgrad_torch",
        ),
        table_name=KIND,
        args_schema=GroupedGemmWgradArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "torch._grouped_mm(input.t(), output_grad, offs): the 2-D × 2-D "
                "grouped GEMM the autograd of TorchTitan's GroupedExperts runs for the expert "
                "weight gradient."
            ),
            url="https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/moe/moe.py",
        ),
    )
)

__all__ = ["KIND"]
