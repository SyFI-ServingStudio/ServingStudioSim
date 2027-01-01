"""DSA persistent decode top-k index-selection kernel kind."""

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

KIND: str = "dsa_persistent_topk_decode"


@dataclass(frozen=True)
class DsaPersistentTopkDecodeArgs(KernelArgs):
    batch_size: int = arg(unit="requests", doc="Requests decoded together.")
    context_len: int = arg(unit="tokens", doc="Longest valid logit prefix per request.")
    next_n: int = arg(unit="tokens", doc="Query rows per request in a decode step.")
    max_model_len: int = arg(unit="tokens", doc="Visible width of each logit row.")
    top_k: int = arg(unit="tokens", doc="Selected request-local positions per query row.")
    logits_row_stride: int = arg(unit="elements", doc="Physical spacing between logit rows.")
    logits_dtype: DType = arg(doc="Element type of the indexer logits.")
    index_dtype: str = arg(doc="Element type of the selected positions.")
    context_mode: str = arg(
        doc="Pattern of valid prefix lengths across requests: uniform_random gives all one "
        "length, ragged_random_<shape>_fill<NN> unequal ones, the longest context_len, and "
        "max_ragged one logit less per request. The scores are standard normal draws. "
        "uniform_measured is uniform_random with the scores drawn from a live indexer's; only "
        "old GB200 rows have it, and it cannot be measured any more."
    )


DOC = KernelDoc(
    title="Decode indexer top-k",
    summary="Select request-local token positions from indexer logits for each DSA decode query.",
    description=(
        "In decode, the DSA indexer keeps the top_k highest-scoring positions "
        "of each query row; sparse MLA attention then reads only those. Each "
        "request has next_n rows. With context_mode uniform_random, a request's rows "
        "have valid lengths context_len − next_n + 1 to context_len; with "
        "max_ragged, request b has max(0, context_len − b) logits, and its rows are "
        "shortened by next_n in the same way. "
        "In ragged_random_<shape>_fill<NN> the longest request has context_len and "
        "all requests together NN% of batch_size · context_len: power rises to the "
        "last request, exp falls from the first, one_long is the first long and the "
        "rest equal. "
        "A row no longer than top_k yields only its own positions. "
        "The logits are FP32 in rows padded to logits_row_stride, seeded "
        "standard normal draws; max_ragged repeats one drawn row."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "uniform_random: "
        "length[j] = context_len − next_n + 1 + (j mod next_n); "
        "max_ragged: request b's row j has max(0, max(0, context_len − b) − next_n + 1 + j); "
        "ragged_random: as uniform_random, from each request's own context",
        "output[j] = top_k positions from logits[j, :length[j]], or natural positions "
        "when length[j] ≤ top_k",
        "rows = batch_size · next_n; logical bytes = 4 · Σ_j length[j] + 4 · rows "
        "+ 4 · rows · top_k",
        "GB/s = logical bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        "CUPTI kernel time with the L2 cache flushed before each call, over every launch of "
        "the call: for vllm_cuda and vllm_fork_cuda the workspace memset and the persistent "
        "kernel, for torch its separate launches, after five warm-up calls. A vllm_cuda, "
        "vllm_cuda_graph or vllm_cuda_cooperative time is the "
        "mean over 32 draws of the scores, launched equally often; deep_select and flashinfer_gvr2 "
        "are timed over every launch of their call with one draw. Operand construction and "
        "the output checks run "
        "before timing."
    ),
    caveats=(
        "Time follows the score distribution, and normal scores cost more than a served "
        "indexer's. On B200 with vLLM v0.36.0, against draws from the scores one served run "
        "recorded: up to 32 rows 0 to 17% more, the most at 32,768 keys; 33 to 64 rows up to 25% "
        "more, as 8 requests of 6 rows each at 262,144 keys.",
        "Above 64 rows and from 786,432 keys on, the sampled top-k often misses its cutoff and "
        "rescans a whole row, about 9 times slower than the launch that does not. How often "
        "depends on the scores: the mean differs up to 2.4x between the two distributions, "
        "either way.",
        "Steps of that served run, replayed on another vLLM build than its own, came out within "
        "3% on average for 2 to 6 rows; the share of the build and that of the scores are not "
        "separated. At 7 and 8 rows the replay is 32 to 35% below the recorded time, and part of "
        "that is unexplained.",
        "Above 64 rows the op switches to a sampled top-k when the host max_seq_len "
        "reaches 98304 (top_k 512) or 65536 (top_k 1024 and 2048); serving passes the token "
        "max_seq_len, vllm_cuda the row length. On B200 the difference "
        "measured within 2% at 37,500 and 75,000. "
        "Under a full CUDA graph the bound is the capture-time max_model_len; "
        "vllm_cuda_graph passes that.",
        "GB/s counts the valid FP32 logits, one int32 length and top_k int32 "
        "outputs per row, not padding, scratch space or physical transactions.",
        "578 B200 rows of vllm_cuda of 20 us and more that deployments read keep the times of "
        "an earlier timer. 10 pairs of an old and a new time in the same ranges of duration "
        "differ by at most 0.1% in a range's median; the largest single difference is 6%.",
    ),
    reference="profiling.runners.attention.dsa_persistent_topk_decode_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_persistent_topk_decode",
            function_name="profile_dsa_persistent_topk_decode_torch",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="PyTorch's vectorized topk composite, with natural-index output for short rows."
        ),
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
            module_name="profiling.runners.attention.dsa_persistent_topk_decode",
            function_name="profile_dsa_persistent_topk_decode_vllm_cuda",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=("vLLM's persistent_topk, called with the batch's row length as max_seq_len."),
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_fork_cuda",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_persistent_topk_decode_fork",
            function_name="profile_dsa_persistent_topk_decode_vllm_fork_cuda",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "persistent_topk as built in the pinned vLLM fork: one persistent "
                "kernel picks a histogram, medium or multi-CTA radix path by row "
                "length, with a filtered top-k kernel above batch 32."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/persistent_topk.cuh",
        ),
    )
)


# The same indexer call sites dispatch here for at most 64 rows: vLLM
# model_executor/layers/indexer_topk.py:215-254. The op picks this backend
# by row count, as the framework does; it is never a min over backends. The
# kernel is built for SM90 and newer (CMakeLists.txt COOPERATIVE_TOPK_ARCHS,
# SM12x included); only vLLM's dispatch skips it on the SM12x family.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda_cooperative",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
            min_compute_capability=(9, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_persistent_topk_decode_cooperative",
            function_name="profile_dsa_persistent_topk_decode_vllm_cuda_cooperative",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's cooperative_topk: one cooperative radix select for up to 64 "
                "rows; rejects larger batches."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/cooperative_topk.cu",
        ),
    )
)


# The fork's explicit decode top-k backend (kernel_config.sparse_indexer_topk_backend
# = "deep_select", model_executor/layers/indexer_topk.py:186-195, 290-292): exact
# FP32 top-k over each row's [0, end) prefix. SM100a/SM103a only (the 10.x family).
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deep_select",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_persistent_topk_decode_deep_select",
            function_name="profile_dsa_persistent_topk_decode_deep_select",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "DeepSelect's exact FP32 top-k (torch.ops.deep_select.topk) over each "
                "row's valid prefix; the fork's opt-in decode top-k on SM100."
            ),
            url="https://github.com/vllm-project/DeepSelect",
        ),
    )
)


# A decode step replayed from a full CUDA graph calls persistent_topk with the
# capture-time host bound max_seq_len = max_model_len, which from 98304 up
# selects sampled_topk_kernel for every row count above the cooperative ceiling.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda_graph",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_persistent_topk_decode",
            function_name="profile_dsa_persistent_topk_decode_vllm_cuda_graph",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's persistent_topk as a full CUDA graph replays it: the same "
                "op as vllm_cuda, launched with the capture-time host bound "
                "max_seq_len = max_model_len instead of the row length."
            ),
        ),
    )
)


# FlashInfer's gvr2 is built for the SM10x family (vLLM ops/qsa_indexer.py
# `use_gvr2_topk`). It picks its engine from the logits width, max_model_len.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_gvr2",
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_persistent_topk_decode_gvr2",
            function_name="profile_dsa_persistent_topk_decode_flashinfer_gvr2",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer's gvr2 exact top-k (run_varlen, no hint): one launch over "
                "all rows, each with its own valid length."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/topk_varlen/kernels/gvr2_topk_host.py",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_radix",
        # FilteredTopK needs 128 KiB of shared memory per SM (FlashInfer topk.py
        # `can_implement_filtered_topk`), which SM12x cannot give.
        supports=BackendSupport(
            compute=frozenset({DType.FP32}),
            sm_targets=frozenset({"sm_90a", "sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_persistent_topk_decode_flashinfer_radix",
            function_name="profile_dsa_persistent_topk_decode_flashinfer_radix",
        ),
        table_name=KIND,
        args_schema=DsaPersistentTopkDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer's radix_topk_ragged_transform with the graph-safe filtered kernel, "
                "as SGLang's pooled-key indexer calls it: one block per row."
            ),
        ),
    )
)
