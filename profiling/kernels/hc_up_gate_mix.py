"""Hyper-connection up projection with the gated mean over the streams, in one launch."""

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
    hc_mult: int = arg(unit="streams", doc="Parallel residual streams per token.")
    low_rank: int = arg(unit="elements", doc="Width of the low-rank projection.")
    hidden_dtype: DType = arg(doc="Element type of the inputs, the weight and the outputs.")


DOC = KernelDoc(
    title="HC up projection + gate mix",
    summary=(
        "Project the low-rank rows to a gate for every stream feature and average the "
        "gated streams into one block input, in one launch."
    ),
    description=(
        "The last two steps of a gated hyper-connection module. The GEMM produces "
        "hc_mult·hidden_size gate values a token; the block input is the mean over the "
        "hc_mult streams of sigmoid(gate)·x, where x is the normalized residual. The "
        "gate never reaches memory."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "g = y · Wᵀ; out = (1 / hc_mult) · Σ_j σ(g_j) · x_j",
        "bytes = 2 · ((low_rank + hc_mult·hidden_size + hidden_size) · num_tokens "
        "+ low_rank·hc_mult·hidden_size)",
        "GB/s = bytes / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Three warm-up calls and a comparison with an independent "
        "PyTorch reference precede capture; every launch of the call is counted."
    ),
    caveats=(
        "GB/s counts the weight and the token rows read and written once.",
        "Few and many rows run different kernels; the engine's rule picks one by num_tokens.",
    ),
    reference="profiling.runners.mhc.hc_reference",
)


# The row rule and both kernels of the backend are those vLLM uses on SM100.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_auto",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(10, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.mhc.hc_fused_vllm",
            function_name="profile_hc_up_gate_mix_vllm_auto",
        ),
        table_name=KIND,
        args_schema=HcUpGateMixArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused up projection: CuTe up to 32 rows, tcgen05 above.",
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/models/qwen4_exp/nvidia/hyperconnection.py",
        ),
    )
)

__all__ = ["KIND", "HcUpGateMixArgs"]
