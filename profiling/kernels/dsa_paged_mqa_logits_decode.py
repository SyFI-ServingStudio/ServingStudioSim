"""DSA paged-decode MQA-logits kernel kind."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND: str = "dsa_paged_mqa_logits_decode"
MOVED_BYTES = RunnerRef("profiling.runners.attention.dsa_paged_mqa_logits_decode", "moved_bytes")


@dataclass(frozen=True)
class DsaPagedMqaLogitsDecodeArgs(KernelArgs):
    batch_size: int = arg(unit="requests", doc="Requests decoded together.")
    context_len: int = arg(unit="tokens", doc="Index keys cached by the longest request.")
    next_n: int = arg(unit="tokens", doc="New query tokens per request.")
    max_model_len: int = arg(unit="tokens", doc="Allocated width of each score row.")
    num_heads: int = arg(unit="heads", doc="Indexer query heads scored against each key.")
    head_dim: int = arg(unit="elements", doc="Elements in each query and key head.")
    block_size: int = arg(unit="tokens", doc="Index-key tokens per cache page.")
    q_dtype: DType = arg(doc="Element type of indexer queries.")
    cache_dtype: DType = arg(doc="Element type of cached index keys.")
    scale_dtype: DType = arg(doc="Element type of per-key quantization scales.")
    weight_dtype: DType = arg(doc="Element type of per-query, per-head weights.")
    output_dtype: DType = arg(doc="Element type of the score matrix.")
    context_mode: str = arg(doc="Distribution of context lengths across requests.")
    page_mapping: str = arg(doc="Assignment of logical pages to physical cache pages.")
    cache_format: str = arg(doc="Page layout and scale format of the cached keys.")
    clean_logits: bool = arg(doc="Whether unused score positions are initialized.")


DOC = KernelDoc(
    title="Decode indexer logits",
    summary="Score decode queries against paged index keys and reduce across indexer heads.",
    description=(
        "In decode, the DSA indexer scores each request's cached keys: per "
        "head, the ReLU of the query-key dot product, weighted by head and "
        "summed, then multiplied by the key's scale. Keys are FP8 in pages "
        "that hold their keys followed by one FP32 scale per key. Two layouts "
        "are measured. With page_mapping unique_scattered and context_mode "
        "uniform, every request has context_len keys in scattered pages; with "
        "ragged_<shape>_fill<NN> the longest request has context_len keys and all "
        "together NN% of batch_size · context_len (power rises to the last request, "
        "exp falls from the first, one_long is the first long and the rest equal). With "
        "request_contiguous and max_ragged, request b has max(1, context_len − "
        "b) keys in consecutive pages padded to a 576-byte stride. max_model_len"
        " only sets the width of the score rows, and the work is counted in "
        "whole pages."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "logit[q, k] = scale[k] · Σₕ weight[q, h] · ReLU(query[q, h] · key[k])",
        "length[b] = context_len (uniform), max(1, context_len − b) (max_ragged) or the "
        "ragged shape's",
        "K = Σ_b block_size · ⌈length[b] / block_size⌉; C = next_n · K; "
        "P = ⌈context_len / block_size⌉",
        "passes = ⌈next_n · num_heads / 128⌉",
        "TFLOPS = 2 · C · num_heads · head_dim / time",
        "B = batch_size · next_n · num_heads · head_dim "
        "+ 4 · batch_size · next_n · num_heads + (head_dim + 4) · K · passes "
        "+ 4 · batch_size · P + 4 · batch_size · next_n + 4 · C",
        "GB/s = B / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        "torch gathers the pages and runs the math in FP32 as separate "
        "launches, and CUPTI counts all of them, with the L2 cache flushed "
        "before each call, after five warm-up calls. deepgemm_fp8 "
        "builds its scheduling metadata and runs once before the capture; for "
        "scattered pages that run's first request is checked against the torch"
        " composite. CUPTI then counts, with the L2 cache flushed before each "
        "launch, only the paged_mqa_logits kernel (sm90_fp8_paged_mqa_logits on"
        " H200, sm100_paged_mqa_logits on B200) for scattered pages and every "
        "launch of the call for request-contiguous pages."
    ),
    caveats=(
        "Uniform rows give every request the same context length and every "
        "logical page its own physical page.",
        "Both backends' TFLOPS and GB/s use the page-rounded DeepGEMM schedule;"
        " GB/s excludes the scheduling metadata, torch intermediates and "
        "physical transactions.",
        "GB/s counts each request's keys once per pass, not once per query "
        "row: DeepGEMM on SM100 scores up to 128 query-head rows per pass over "
        "the keys (next_n ≤ 4 at 32 heads), so next_n 5–8 at 32 heads reads "
        "them twice. The pass width is read off B200 timings and the kernel's "
        "Q-block tiling; SM90 rows (next_n 1) are one pass either way.",
        "B200 deepgemm_fp8 rows come from two timings. Uniform rows with 32 heads and "
        "next_n 1, 6 or 8 were measured as described here, except six with next_n 8. "
        "Every row with 64 heads, with 32 heads and next_n 2, 3, 4, 5 or 7, or with "
        "ragged contexts is older and probably reads low when short. On the 5,674 rows "
        "measured both ways (32 heads only), the old time was a median 42% low at "
        "3–5 us, 36% at 5–10 us and 13% at 10–20 us; from 20 us up it was a median "
        "4% low, but above 50 us 228 of 964 old times were more than 1.5 times too high, "
        "213 of them at next_n 6.",
    ),
    reference="profiling.runners.attention.dsa_paged_mqa_logits_decode_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            kv=frozenset({DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_paged_mqa_logits_decode",
            function_name="profile_dsa_paged_mqa_logits_decode_torch",
        ),
        table_name=KIND,
        args_schema=DsaPagedMqaLogitsDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "PyTorch paged-key gather and FP32 query-key scoring as a multi-launch composite."
            )
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_fp8",
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            kv=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_90a", "sm_100f", "sm_120f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_paged_mqa_logits_decode",
            function_name="profile_dsa_paged_mqa_logits_decode_deepgemm_fp8",
        ),
        table_name=KIND,
        args_schema=DsaPagedMqaLogitsDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "DeepGEMM's paged MQA logits through vLLM's deep_gemm wrapper "
                "(fp8_paged_mqa_logits, named fp8_fp4_paged_mqa_logits in the vLLM "
                "fork), reading paged FP8 keys."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_fp4",
        # DeepInfer's DeepGEMM: SM100 is the only arch with the FP4 (MX scale)
        # paged path; attention.hpp asserts MX scales iff arch_major == 10.
        supports=BackendSupport(
            compute=frozenset({DType.MXFP4_E2M1}),
            kv=frozenset({DType.MXFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_paged_mqa_logits_decode_deepinfer",
            function_name="profile_dsa_paged_mqa_logits_decode_deepgemm_fp4",
        ),
        table_name=KIND,
        args_schema=DsaPagedMqaLogitsDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="deepinfer_env",
        doc=BackendDoc(
            summary=(
                "DeepGEMM fp8_fp4_paged_mqa_logits with FP4 E2M1 Q and keys (UE8M0 "
                "scales per 32), bf16 weights and logits, as DeepInfer's decode "
                "indexer calls it: one row per verify token, indices naming each "
                "row's request (cache_format page_planar_fp4_ue8m0_scale; "
                "scale_dtype mxfp4_e2m1 = the format's own block scales)."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)
