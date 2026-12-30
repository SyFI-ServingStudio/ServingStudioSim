"""The candidate source layer's block selection (``candidate_block_topk``).

Wire string: ``"candidate_block_topk"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/candidate_block_topk.rs``.

One call of vLLM's ``select_candidate_blocks`` (``model_executor/kernels/
attention/dsa/candidate_blocks.py``): the maximum of every ``block_size`` keys
of each logits row, the ``candidate_blocks`` highest of them per row, and their
block numbers. The engine issues these launches together, always in this order.

Why not a backend of ``candidate_block_max``: that kind is the block maxima
alone, on bf16 logits as wide as the longest row. Here the launch also selects,
the logits are fp32, and in decode the matrix is as wide as ``max_model_len``
whatever the rows hold.
"""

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

KIND = "candidate_block_topk"


@dataclass(frozen=True)
class CandidateBlockTopkArgs(KernelArgs):
    num_queries: int = arg(unit="tokens", doc="Logits rows.")
    num_keys: int = arg(unit="tokens", doc="Columns of the logits matrix.")
    context_len: int = arg(unit="tokens", doc="Valid keys of the longest row.")
    block_size: int = arg(unit="tokens", doc="Keys per scored block.")
    candidate_blocks: int = arg(unit="blocks", doc="Blocks kept per row.")
    logits_dtype: DType = arg(doc="Element type of the logits and block scores.")
    span_mode: str = arg(
        doc="uniform: every row holds context_len keys (decode). single_causal_tail: "
        "the rows are the last queries of one context, each one key longer than the "
        "row before it, and context_len = num_keys (prefill)."
    )


DOC = KernelDoc(
    title="Indexer candidate block selection",
    summary="Score every block of keys by its highest logit and keep each row's best blocks.",
    description=(
        "Each row of indexer logits is reduced to one score per block_size keys, the "
        "newest block is pinned, and the candidate_blocks best blocks are written as "
        "int32 block numbers, padded with -1. Later layers then look only at these blocks."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "S = Σ valid keys over the rows",
        "bytes = 4 · S + 4 · num_queries · candidate_blocks",
    ),
    default_metric="time_ms",
    method=CUPTI_METHOD
    + " All launches of the call count. The selection is checked on three rows first.",
    caveats=(
        "torch.topk changes algorithm with the row and block counts (aten TensorTopK.cu "
        "should_use_multiblock); the grid has points on both sides.",
    ),
)

_MODULE = "profiling.runners.attention.candidate_blocks_vllm"
_URL = (
    "https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/"
    "attention/dsa/candidate_blocks.py"
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_torch_topk",
        supports=BackendSupport(compute=frozenset({DType.FP32})),
        runner_ref=RunnerRef(
            module_name=_MODULE, function_name="profile_candidate_block_topk_vllm_torch_topk"
        ),
        table_name=KIND,
        args_schema=CandidateBlockTopkArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM without DeepSelect: Triton block scores over the whole width, "
                "torch.topk, Triton store."
            ),
            url=_URL,
        ),
    )
)

# DeepSelect is built for the SM10x family only (dsa_topk_prefill's deep_select).
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_deep_select",
        supports=BackendSupport(compute=frozenset({DType.FP32}), sm_targets=frozenset({"sm_100f"})),
        runner_ref=RunnerRef(
            module_name=_MODULE, function_name="profile_candidate_block_topk_vllm_deep_select"
        ),
        table_name=KIND,
        args_schema=CandidateBlockTopkArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM with DeepSelect: Triton block scores over the valid keys and DeepSelect; "
                "with fewer than candidate_blocks blocks vLLM itself falls back to torch.topk."
            ),
            url=_URL,
        ),
    )
)
