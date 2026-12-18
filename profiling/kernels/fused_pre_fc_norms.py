"""MTP draft prelude: the embedding and hidden Gemma RMSNorms in one launch."""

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

KIND = "fused_pre_fc_norms"


@dataclass(frozen=True)
class FusedPreFcNormsArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Token rows.")
    embedding_size: int = arg(unit="elements", doc="Width of the token-embedding rows.")
    hidden_size: int = arg(unit="elements", doc="Width of the backbone hidden rows.")
    hidden_dtype: DType = arg(doc="Element type of both inputs, the weights and the outputs.")


DOC = KernelDoc(
    title="Fused MTP pre-FC norms",
    summary=(
        "Gemma RMSNorm of the draft layer's token embedding and of the backbone hidden, "
        "in one launch with two separate outputs."
    ),
    description=(
        "A draft layer's two pre-FC norms are independent: one program per token loads "
        "the embedding row and the (flattened multi-stream) hidden row, normalizes each "
        "over its whole width with its own Gemma (1 + w) weight and stores two contiguous "
        "outputs that feed separate FC GEMMs. The launch is PDL-enabled. Inputs are "
        "seeded random bf16 rows."
    ),
    category="Normalization",
    subcategory="RMSNorm",
    formula=(
        "y_e = e / √(mean(e²) + ε) · (1 + w_e);  y_h = h / √(mean(h²) + ε) · (1 + w_h)",
        "GB/s = 2 · num_tokens · 2 · (embedding_size + hidden_size) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Three warm-up calls and a comparison with an independent "
        "PyTorch reference precede capture; every launch of the call is counted."
    ),
    caveats=(),
    reference="profiling.runners.norm.gemma_rms_norm_reference",
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(8, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.norm.fused_pre_fc_norms_vllm_triton",
            function_name="profile_fused_pre_fc_norms_vllm_triton",
        ),
        table_name=KIND,
        args_schema=FusedPreFcNormsArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's fused_pre_fc_norms_split Triton op.",
            url="https://github.com/vllm-project/vllm/blob/d38892d99d/vllm/kernels/triton/fused_pre_fc_norms.py",
        ),
    )
)

__all__ = ["KIND", "FusedPreFcNormsArgs"]
