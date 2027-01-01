"""DSA prefill indexer scoring and top-k in one kernel, with no score matrix."""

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

KIND = "dsa_mqa_topk_prefill"


@dataclass(frozen=True)
class DsaMqaTopkPrefillArgs(KernelArgs):
    num_queries: int = arg(unit="tokens", doc="Query rows, the last tokens of one request.")
    num_keys: int = arg(unit="tokens", doc="Index keys visible to the last query.")
    num_heads: int = arg(unit="heads", doc="Index query heads scored against each key.")
    head_dim: int = arg(unit="elements", doc="Width of each query head and key.")
    top_k: int = arg(unit="keys", doc="Keys selected per query.")
    dtype: DType = arg(doc="Element type of the index queries and keys.")


DOC = KernelDoc(
    title="Prefill indexer selection",
    summary="Score each prefill query against its visible keys and keep the top_k in one kernel.",
    description=(
        "For each query and visible key: the ReLU of every head's dot product, weighted by "
        "head, summed, and multiplied by the key's scale. The kernel keeps the best keys "
        "while it scans and writes only their indices, in no order, where the separate path "
        "writes a score matrix and then selects from it. Query i sees "
        "num_keys − num_queries + 1 + i keys."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "score[q, k] = scale[k] · Σₕ weight[q, h] · ReLU(query[q, h] · key[k])",
        "ids[q] = argtop_k(score[q, visible k])",
        "V = num_queries·num_keys − num_queries·(num_queries − 1)/2",
        "TFLOPS = 2·num_heads·head_dim·V / time",
        "GB/s = (num_queries·(num_heads·head_dim + 4·num_heads + 8 + 4·top_k) "
        "+ num_keys·(head_dim + 4)) / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} Every launch of the call counts: two that expand the key scales to "
        "fp32, one that fills a counter, and the fused kernel. The selected scores of three "
        "rows are checked against fp32 PyTorch first."
    ),
    caveats=(
        "Queries, keys and head weights are random. The kernel drops keys below a running "
        "threshold, so its time depends on the scores.",
        "One request. Each SM scans the keys of eight rows at a time, so the time steps up "
        "each time num_queries passes a multiple of eight times the SM count.",
        "GB/s counts each key once; every group of eight rows reads the keys again.",
    ),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_mqa_topk_prefill_vllm",
            function_name="profile_dsa_mqa_topk_prefill",
        ),
        table_name=KIND,
        args_schema=DsaMqaTopkPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}), sm_targets=frozenset({"sm_100f"})
        ),
        subprocess_env="vllm_nightly_env",
        doc=BackendDoc(
            summary=(
                "vLLM nightly's (c314ea5e) fused_mqa_topk_prefill for 32 heads of 128. vLLM "
                "takes it when the longest row sees 65,536 keys at top_k 2,048, or 32,768 at a "
                "smaller top_k."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/attention/dsa/fused_mqa_topk.py",
        ),
    )
)

__all__ = ["KIND"]
