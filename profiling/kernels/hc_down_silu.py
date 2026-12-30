"""Hyper-connection down projection with SiLU on its low-rank columns, in one launch."""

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
    hc_mult: int = arg(unit="streams", doc="Parallel residual streams per token.")
    low_rank: int = arg(unit="elements", doc="Width of the low-rank projection.")
    hidden_dtype: DType = arg(doc="Element type of the inputs, the weight and the outputs.")


DOC = KernelDoc(
    title="HC down projection + SiLU",
    summary=(
        "Project the normalized residual streams to a low rank and apply SiLU, in one "
        "launch that also computes the injection logits."
    ),
    description=(
        "The first two steps of a gated hyper-connection module. One GEMM reads the "
        "token's hc_mult normalized streams as one row and writes low_rank + hc_mult "
        "columns: the low-rank columns are divided by hc_mult and go through SiLU, the "
        "other hc_mult are the logits that later write the sublayer's output back. The "
        "weight is padded to a multiple of 16 rows, which the kernels skip."
    ),
    category="Normalization",
    subcategory="Hyper-connections",
    formula=(
        "[z, inj] = x · Wᵀ; y = SiLU(z / hc_mult)",
        "bytes = 2 · ((hc_mult·hidden_size + low_rank + hc_mult) · num_tokens "
        "+ (low_rank + hc_mult)·hc_mult·hidden_size)",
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
            function_name="profile_hc_down_silu_vllm_auto",
        ),
        table_name=KIND,
        args_schema=HcDownSiluArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused down projection: CuTe split-K for few rows, tcgen05 above.",
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/models/qwen4_exp/nvidia/hyperconnection.py",
        ),
    )
)

__all__ = ["KIND", "HcDownSiluArgs"]
