"""MLA query RoPE and FP8 packing."""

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

KIND = "mla_query_rope_fp8_quant"


@dataclass(frozen=True)
class MlaQueryRopeFp8QuantArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows processed together.")
    num_heads: int = arg(unit="heads", doc="Query heads per row.")
    latent_dim: int = arg(unit="elements", doc="Latent width per head.")
    rope_dim: int = arg(unit="elements", doc="Rotated width per head.")
    num_index_heads: int = arg(unit="heads", doc="Indexer query heads; 0 for none.")
    index_head_dim: int = arg(unit="elements", doc="Indexer width per head; 0 for none.")


DOC = KernelDoc(
    title="MLA query RoPE and FP8 packing",
    summary="Rotate the RoPE half of MLA queries and pack latent and RoPE halves as one FP8 query.",
    description=(
        "The latent half, already projected to the key latent, and the rotated RoPE "
        "half are quantized under one static scale. With index heads the launch also "
        "rotates and quantizes a sparse indexer query and scales its FP32 head weights."
    ),
    category="Quantization",
    formula=(
        "Q = FP8([latent; RoPE(q_rope)] / scale)",
        "logical bytes = T·(3·H·(latent_dim + rope_dim) + 3·Hi·Di + 8·Hi)",
        "GB/s = logical bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} The output is checked before timing.",
    caveats=(
        "Rotary angles are real; queries are random.",
        "The launch is timed alone. It may start before the launch ahead of it on its stream "
        "ends; queued behind the per-head multiply that writes its latent half, it took 52.2 us "
        "against 36.6 alone on a B200 at 2,048 tokens and 64 heads, and 38.4 with that early "
        "start turned off.",
    ),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cutedsl",
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.mla_token_ops_vllm",
            function_name="profile_mla_query_rope_fp8_quant",
        ),
        table_name=KIND,
        args_schema=MlaQueryRopeFp8QuantArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_100f"})),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary="vLLM nightly's (c314ea5e) fused_q on its CuTe DSL kernel.",
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v32/nvidia/ops/fused_q_cutedsl.py",
        ),
    )
)

__all__ = ["KIND"]
