"""Hyper-connection up projection fused with the sigmoid gate and the stream mean."""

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

KIND = "hc_up_gate_mix"


@dataclass(frozen=True)
class HcUpGateMixArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Token rows.")
    hidden_size: int = arg(unit="elements", doc="Features in each residual stream.")
    hc_mult: int = arg(unit="streams", doc="Parallel residual streams per token (4).")
    hc_lowrank: int = arg(unit="elements", doc="Low-rank width of the HC mix.")
    hidden_dtype: DType = arg(doc="Element type of the streams, the weights and the output.")


DOC = KernelDoc(
    title="HC up projection + gate mix",
    summary=(
        "One launch for a gated HC module's low-rank up projection, sigmoid gate and "
        "mean over the residual streams."
    ),
    description=(
        "The SiLU'd low-rank activations [M, hc_lowrank] multiply the up weight "
        "[hc_mult·hidden_size, hc_lowrank]; each stream's gate sigmoid(low @ W_sᵀ) "
        "scales that stream's normalized residual and the block input is the mean over "
        "the streams. vLLM's CuTe-DSL HcUpGateMixSmallM runs the GEMM on warp MMAs and "
        "keeps the gate in registers, so the [M, hc_mult·hidden_size] gate never reaches "
        "memory. The low-rank input is a column view of the down projection's output, "
        "as in the model. The runner makes the model's SM100 choice: the CuTe-DSL launch up "
        "to M = 32, the tcgen05 kernel (hc_up_gate_mix_tcgen05) above. Inputs are "
        "seeded random bf16."
    ),
    category="GEMM",
    formula=(
        "out = (1 / hc_mult) · Σ_s σ(low @ W_sᵀ) · x_s",
        "GB/s = 2 · (num_tokens·(hc_lowrank + hc_mult·hidden_size + hidden_size) "
        "+ hc_mult·hidden_size·hc_lowrank) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Three warm-up calls and a comparison with an independent "
        "PyTorch reference precede capture; every launch of the call is counted."
    ),
    caveats=(
        "The tcgen05 kernel is instantiated only for the (hidden_size, hc_lowrank) shapes "
        "in vLLM's SM100_DOWN_MIN_M; other shapes cover M <= 32.",
    ),
    reference="profiling.runners.mhc.hc_reference",
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_gated_residual",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(8, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.hc_fused_vllm_gated_residual",
            function_name="profile_hc_up_gate_mix_vllm_gated_residual",
        ),
        table_name=KIND,
        args_schema=HcUpGateMixArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused HC up+gate-mix launch as GatedResidual dispatches it on SM100.",
            url="https://github.com/vllm-project/vllm/blob/d38892d99d/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py",
        ),
    )
)

__all__ = ["KIND", "HcUpGateMixArgs"]
