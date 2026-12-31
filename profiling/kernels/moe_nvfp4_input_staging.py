"""MoE NVFP4 input staging."""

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

KIND = "moe_nvfp4_input_staging"


@dataclass(frozen=True)
class MoeNvfp4InputStagingArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows processed together.")
    hidden_size: int = arg(unit="elements", doc="Row width.")
    top_k: int = arg(unit="experts", doc="Experts per row.")
    num_local_experts: int = arg(
        unit="experts", doc="Experts on this GPU, whose scales are written."
    )
    shared_dtype: str = arg(doc="Shared-expert input format; none without a fused shared expert.")


DOC = KernelDoc(
    title="MoE NVFP4 input staging",
    summary="Quantize MoE input rows to NVFP4, and to MXFP8 for a fused shared expert.",
    description=(
        "Before a fused MoE launch, each row is scaled by its own maximum and quantized "
        "to E2M1 with one E4M3 scale per 16 values, its top-k ids and weights are "
        "copied to the launch buffers, and the MXFP8 copy the shared expert reads is "
        "written. "
    ),
    category="MoE",
    subcategory="Routing and combine",
    formula=(
        "x = NVFP4(h / row scale); shared x = MXFP8(h)",
        "logical bytes = T·(2·D + D/2 + D/16 + 4 + 16·top_k) + 8·experts, plus T·(D + "
        "D/32) for the shared copy",
        "GB/s = logical bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} The output is checked before timing.",
    caveats=("Rows and top-k ids are random.",),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.moe_nvfp4_input_staging_vllm",
            function_name="profile_moe_nvfp4_input_staging",
        ),
        table_name=KIND,
        args_schema=MoeNvfp4InputStagingArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_100f"})),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary="vLLM nightly's (c314ea5e) prepare_megamoe_nvfp4_inputs.",
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/prepare_megamoe.py",
        ),
    )
)

__all__ = ["KIND"]
