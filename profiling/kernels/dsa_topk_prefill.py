"""DSA prefill top-k index-selection kernel kind."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg, optional_arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND: str = "dsa_topk_prefill"


@dataclass(frozen=True)
class DsaTopkPrefillArgs(KernelArgs):
    num_queries: int = arg(unit="tokens", doc="Query rows whose index scores are selected.")
    num_keys: int = arg(unit="tokens", doc="Index-key columns in each score row.")
    num_sequences: int = arg(unit="requests", doc="Sequences represented by the score matrix.")
    top_k: int = arg(unit="tokens", doc="Selected key positions written per query.")
    logits_row_stride: int = arg(unit="elements", doc="Allocated elements between score rows.")
    logits_dtype: DType = arg(doc="Element type of the input index scores.")
    index_dtype: str = arg(doc="Element type of selected key positions.")
    span_mode: str = arg(doc="Rule defining the valid key range of each query.")
    queries_per_key: int | None = optional_arg(
        unit="tokens",
        absent=1,
        doc=(
            "Consecutive queries per index key: a pooled indexer completes one key every N "
            "positions, so the valid range grows by one key every N "
            "queries. Absent at one key per token."
        ),
    )


DOC = KernelDoc(
    title="Prefill indexer top-k",
    summary="Choose the highest-scoring index-key positions for each prefill query.",
    description=(
        "After the prefill scores, the DSA indexer keeps the top_k "
        "highest-scoring keys for each query; sparse attention then reads only "
        "those. The measurement uses one sequence whose last num_queries tokens"
        " are the queries, so query i has num_keys − ⌈(num_queries − 1 − i) / "
        "queries_per_key⌉ valid scores. Scores are FP32 in rows padded to logits_row_stride."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "indices[q] = top_k(valid logits[q])",
        "S = Σ valid scores over the queries",
        "GB/s = (4 · S + 8 · num_queries + 4 · num_queries · top_k) / time",
        "SGLang GB/s = (4 · S + 8 · num_queries + 8 · num_queries · top_k) / time",
    ),
    default_metric="time_ms",
    method=(
        "torch masks and selects as separate launches, and CUPTI counts all of them "
        "after five warm-up calls. vllm_cuda, deep_select, flashinfer_gvr2 and sglang_cuda run once "
        "before the capture; CUPTI then counts only topKPerRowPrefill or "
        "topk_transform_prefill_kernel launches, or every launch of a deep_select "
        "or flashinfer_gvr2 call, with the L2 cache flushed before each. Those "
        "two selections are checked against torch.topk on three rows after the "
        "warm-up call."
    ),
    caveats=(
        "Only one sequence is measured, on seeded normal scores (mean 0, standard "
        "deviation 0.74): unsorted like MQA logits, deterministic, and practically "
        "tie-free. "
        "Rows measured before 2026-10-08 used one sorted linspace row for "
        "every query, which slows vLLM's radix select about 1.7x at long "
        "rows. sglang_cuda takes only top_k = 2048; torch and vllm_cuda take "
        "any top_k.",
        "sglang_cuda is measured without a rescan. Its first pass bins the FP16 "
        "scores four to an octave; when the bin holding the cutoff has 4,096 keys "
        "or more, five more passes over the row follow, 3.4 to 4.1x the time on a "
        "B200 (1, 64 and 1,024 queries, 262,144 and 1,048,576 keys). The "
        "score scale is chosen to keep that bin below 4,096 at every length up to "
        "1,048,576 keys, not taken from served scores, which were not checked. By "
        "formula, for zero-mean normal scores of a scale drawn evenly over one "
        "octave, the rescan happens at 0% of scales up to 131,072 keys, 7% at "
        "262,144, 20% at 524,288 and 33% at 1,048,576; scores with a mean far "
        "from 0 rescan more often. These rows are that one chosen case: at a served load "
        "they do not rank sglang_cuda against the other backends.",
        "deep_select takes no row start, so it fits a span whose rows all "
        "begin at key 0: one request, or a query slice of one. vLLM's prefill "
        "indexer packs several short requests into one call with nonzero row "
        "starts; those calls need vllm_cuda.",
        "GB/s counts valid scores, row bounds and output indices, not padding "
        "or torch intermediates; SGLang also counts its page-table output.",
        "561 B200 rows of deep_select that deployments read keep the times of an earlier timer. "
        "151 pairs of an old and a new time in the same ranges of duration differ by at most "
        "0.9% in a range's median; the largest single difference is 14%.",
    ),
    reference="profiling.runners.attention.dsa_topk_prefill_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_topk_prefill",
            function_name="profile_dsa_topk_prefill_torch",
        ),
        table_name=KIND,
        args_schema=DsaTopkPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(summary="PyTorch masking and topk selection as separate launches."),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_topk_prefill",
            function_name="profile_dsa_topk_prefill_vllm_cuda",
        ),
        table_name=KIND,
        args_schema=DsaTopkPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM topKPerRowPrefill selects positions from each causal score row.",
            url="https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/sampler.cu",
        ),
    )
)

# DeepSelect is built for the SM10x family only: vLLM's
# cmake/external_projects/deepselect.cmake lists "10.0f" (SM100 and SM103) as
# its sole architecture. It ships in the vLLM tree rebased onto 04730e8.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deep_select",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_topk_prefill",
            function_name="profile_dsa_topk_prefill_deep_select",
        ),
        table_name=KIND,
        args_schema=DsaTopkPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "DeepSelect's exact FP32 top-k (torch.ops.deep_select.topk), "
                "which vLLM uses for the decode indexer, over each row's prefix."
            ),
            url="https://github.com/vllm-project/DeepSelect",
        ),
    )
)

# FlashInfer's gvr2 is built for the SM10x family (vLLM
# models/qwen4_exp/nvidia/ops/qsa_indexer.py `use_gvr2_topk`).
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_gvr2",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_topk_prefill",
            function_name="profile_dsa_topk_prefill_flashinfer_gvr2",
        ),
        table_name=KIND,
        args_schema=DsaTopkPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer's gvr2 exact top-k over a window of each row "
                "(run_varlen with row starts), as a prefill indexer calls it."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/topk_varlen/kernels/gvr2_topk_host.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_cuda",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_topk_prefill",
            function_name="profile_dsa_topk_prefill_sglang_cuda",
        ),
        table_name=KIND,
        args_schema=DsaTopkPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang fast_topk_transform_fused: top-k selection that also maps "
                "positions through the page table."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/aot/csrc/elementwise/topk.cu",
        ),
    )
)
