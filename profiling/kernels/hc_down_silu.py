"""Hyper-connection down projection fused with its SiLU epilogue (and the injection logits)."""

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

KIND = "hc_down_silu"


@dataclass(frozen=True)
class HcDownSiluArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Token rows.")
    hidden_size: int = arg(unit="elements", doc="Features in each residual stream.")
    hc_mult: int = arg(unit="streams", doc="Parallel residual streams; also the injection logits.")
    hc_lowrank: int = arg(unit="elements", doc="Low-rank width of the HC mix.")
    hidden_dtype: DType = arg(doc="Element type of the streams, the weights and the outputs.")


DOC = KernelDoc(
    title="HC down projection + SiLU",
    summary=(
        "One launch for a gated HC module's merged low-rank down and injection "
        "GEMM with the SiLU epilogue."
    ),
    description=(
        "The normalized residual streams (K = hc_mult·hidden_size) multiply the merged "
        "[hc_lowrank + hc_mult, K] weight (stored padded to 16 rows). The first "
        "hc_lowrank columns leave as silu(bf16(acc) / hc_mult), the hc_mult injection "
        "logits as bf16(acc); the pad rows are never computed. vLLM's CuTe-DSL "
        "HcDownSiluFma serves M <= 4 and a split-K MMA kernel serves larger M; the "
        "launch is PDL-enabled and prefetches the weights ahead of the dependency wait. "
        "The runner makes the model's SM100 choice: the CuTe-DSL launch below the shape's "
        "SM100_DOWN_MIN_M, the tcgen05 kernel (hc_down_silu_sm100) from it up. Inputs are "
        "seeded random bf16."
    ),
    category="GEMM",
    formula=(
        "[low | inj] = x @ Wᵀ;  low ← silu(low / hc_mult)",
        "GB/s = 2 · (num_tokens·K + n·K + num_tokens·n) / time, n = hc_lowrank + hc_mult",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Three warm-up calls and a comparison with an independent "
        "PyTorch reference precede capture; every launch of the call is counted."
    ),
    caveats=(
        "The tcgen05 kernel is instantiated only for the (hidden_size, hc_lowrank) shapes "
        "in vLLM's SM100_DOWN_MIN_M; other shapes cover M <= 48.",
    ),
    reference="profiling.runners.mhc.hc_reference",
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_gated_residual",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(9, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.hc_fused_vllm_gated_residual",
            function_name="profile_hc_down_silu_vllm_gated_residual",
        ),
        table_name=KIND,
        args_schema=HcDownSiluArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused HC down+SiLU launch as GatedResidual dispatches it on SM100.",
            url="https://github.com/vllm-project/vllm/blob/d38892d99d/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py",
        ),
    )
)

__all__ = ["KIND", "HcDownSiluArgs"]
