"""Batched GEMM with grouped FP8 quantization."""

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

KIND = "batched_gemm_group_fp8_quant"


@dataclass(frozen=True)
class BatchedGemmGroupFp8QuantArgs(KernelArgs):
    num_batches: int = arg(unit="matrices", doc="Heads, each with its own weight.")
    m: int = arg(unit="rows", doc="Rows per head.")
    n: int = arg(unit="columns", doc="Output width per head.")
    k: int = arg(unit="elements", doc="Input width per head.")
    dtype: DType = arg(doc="Input and weight element type.")


DOC = KernelDoc(
    title="Batched GEMM with grouped FP8 quantization",
    summary=(
        "Multiply one query and weight pair per head and write the product as FP8 with "
        "group scales."
    ),
    description=(
        "Each head has its own weight matrix. The products of all heads form one row "
        "per token, quantized to E4M3 with one power-of-two scale per 128 elements, the "
        "operand of an FP8 output projection. "
    ),
    category="Quantization",
    formula=(
        "Y[t, h] = X[t, h] · W[h]; FP8 group = Y / scale",
        "logical bytes = B·(2·M·K + 2·K·N + M·N) + M·B·N/128",
        "GB/s = logical bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} The output is checked before timing.",
    caveats=("Inputs and weights are random.",),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cutedsl",
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.mla_token_ops_vllm",
            function_name="profile_batched_gemm_group_fp8_quant",
        ),
        table_name=KIND,
        args_schema=BatchedGemmGroupFp8QuantArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_100f"})),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary=(
                "vLLM nightly's (c314ea5e) uv_quant, a CuTe DSL tcgen05 GEMM that quantizes in "
                "its epilogue."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/glm_loop/nvidia/ops/uv_quant.py",
        ),
    )
)

__all__ = ["KIND"]
