"""DSA indexer prefill MQA logits over compressed keys, for one request batch."""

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

KIND = "dsa_compressed_mqa_logits_prefill"
MOVED_BYTES = RunnerRef(
    "profiling.runners.attention.dsa_compressed_mqa_logits_prefill_deepgemm", "moved_bytes"
)


@dataclass(frozen=True)
class DsaCompressedMqaLogitsPrefillArgs(KernelArgs):
    query_context_pairs: tuple[tuple[int, int], ...] = arg(
        doc="Per-request query count and context length, in tokens."
    )
    max_model_len: int = arg(unit="tokens", doc="Maximum supported context length per request.")
    max_num_batched_tokens: int = arg(unit="tokens", doc="Maximum query rows in the prefill batch.")
    max_logits_bytes: int = arg(
        unit="bytes", doc="Maximum logits buffer size used when splitting calls."
    )
    compress_ratio: int = arg(
        unit="tokens", doc="Original context tokens represented by one compressed key."
    )
    num_heads: int = arg(unit="heads", doc="Indexer query heads per token.")
    head_dim: int = arg(unit="elements", doc="Elements in each indexer query and key head.")
    q_dtype: DType = arg(doc="Element type of indexer queries.")
    k_dtype: DType = arg(doc="Element type of compressed keys.")
    k_scale_dtype: DType = arg(doc="Element type of per-key scales.")
    weight_dtype: DType = arg(doc="Element type of indexer head weights.")
    output_dtype: DType = arg(doc="Element type of the logits output.")
    clean_logits: bool = arg(
        doc="Whether unwritten output logits are filled with negative infinity."
    )


DOC = KernelDoc(
    title="Compressed prefill indexer logits",
    summary="Score prefill queries against compressed keys for sparse token selection.",
    description=(
        "In prefill over a compressed KV cache, the DSA indexer scores each "
        "query against the compressed keys visible at its position, one key "
        "per compress_ratio context tokens: the ReLU of each head's query-key "
        "dot product, weighted and summed over the heads, times the key's "
        "scale. query_context_pairs sets each request's query count and "
        "context. vLLM takes requests into one call while their queries times "
        "their gathered keys fit the FP32 logits buffer (max_logits_bytes) and the "
        "keys fit theirs; a single request too large for the logits buffer runs "
        "its queries in slices. One row times all the calls of its batch."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "logit(i, j) = Σ_heads weight(i, h) · ReLU(q(i, h) · (k(j) · key_scale(j)))",
        "valid_key_pairs = Σ_i (row_end(i) − row_start(i)), over all chunks",
        "TFLOPS = 2 · valid_key_pairs · 64 · 128 / time",
        "keys_read = keys at least one query of a chunk scores, summed over the chunks",
        "GB/s = (total_queries · 64 · 128 + keys_read · (128 + 4) + valid_key_pairs · 4 + "
        "total_queries · (64 · 4 + 8)) / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} "
        "Sampled rows are checked against a PyTorch computation before timing; "
        "every DeepGEMM call the batch needs is counted together."
    ),
    caveats=(
        "Queries and keys are deterministic FP8 values; projection, "
        "quantization and key gathering are not included.",
        "A key that several queries read is counted once per launch in GB/s: after its first "
        "read it is in L2, or could be: a launch that takes the keys a block at a time keeps "
        "each block there until every query has read it.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_deepgemm_fp8",
        runner_ref=RunnerRef(
            module_name=("profiling.runners.attention.dsa_compressed_mqa_logits_prefill_deepgemm"),
            function_name="profile_dsa_compressed_mqa_logits_prefill_deepgemm",
        ),
        table_name=KIND,
        args_schema=DsaCompressedMqaLogitsPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            kv=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_90a", "sm_100f", "sm_120f"}),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "DeepGEMM fp8_fp4_mqa_logits through vLLM's deep_gemm wrapper, on "
                "unpaged compressed keys."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)

__all__ = ["DsaCompressedMqaLogitsPrefillArgs", "KIND"]
