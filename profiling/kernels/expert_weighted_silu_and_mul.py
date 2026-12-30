"""SiLU-and-mul of always-on shared experts, scaled by each token's weight for the expert."""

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

KIND = "expert_weighted_silu_and_mul"


@dataclass(frozen=True)
class ExpertWeightedSiluAndMulArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows entering the activation.")
    num_experts: int = arg(unit="experts", doc="Experts side by side in each row.")
    hidden_dim: int = arg(
        unit="elements", doc="Width of one expert's gate half and of its up half on the rank."
    )
    dtype: DType = arg(doc="Element type of the input and output.")


DOC = KernelDoc(
    title="Expert-weighted SiLU and mul",
    summary="SiLU-and-mul of every shared expert, scaled by the token's weight for that expert.",
    description=(
        "Experts that every token activates run as one pair of dense GEMMs over their "
        "stacked weights. Between the two, this kernel applies each expert's activation "
        "and multiplies it by the token's weight for that expert, so the second GEMM sums "
        "the experts. A row holds num_experts parts of alternating gate and up elements. "
        "One Triton program covers one token and one block of columns, the largest power "
        "of two that divides hidden_dim, at most 512. Inputs are seeded random bf16 rows."
    ),
    category="Other",
    formula=(
        "y[t, e] = SiLU(gate[t, e]) · up[t, e] · weight[t, e], computed in fp32",
        "GB/s = (6 · hidden_dim + 4) · num_tokens · num_experts / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} A comparison with an independent PyTorch reference precedes "
        "capture; every launch of the call is counted."
    ),
    caveats=("The per-expert factors are 1, as unquantized experts use them.",),
    reference="profiling.runners.elementwise.silu_and_mul_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        # A portable Triton kernel; Triton lowers bf16 only on SM80+.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(8, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.elementwise.silu_and_mul_vllm_triton",
            function_name="profile_expert_weighted_silu_and_mul_vllm_triton",
        ),
        table_name=KIND,
        args_schema=ExpertWeightedSiluAndMulArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's sink_silu_mul_epilogue.",
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling/nvidia/ops/silu_and_mul.py",
        ),
    )
)

__all__ = ["KIND", "ExpertWeightedSiluAndMulArgs"]
