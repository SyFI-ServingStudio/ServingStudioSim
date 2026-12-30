"""Masking indexer logits to the candidate blocks (``candidate_block_mask``).

Wire string: ``"candidate_block_mask"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/candidate_block_mask.rs``.

One call of vLLM's ``apply_candidate_mask`` (``model_executor/kernels/attention/
dsa/candidate_blocks.py``): one launch turns each row's candidate block numbers
into a flag per block, the next writes -inf over every logit outside the
candidates or outside the row's keys. The engine always issues both together.

Why a new kind: no existing kind reads a block list and rewrites a logits
matrix in place.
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

KIND = "candidate_block_mask"


@dataclass(frozen=True)
class CandidateBlockMaskArgs(KernelArgs):
    num_queries: int = arg(unit="tokens", doc="Logits rows.")
    num_keys: int = arg(unit="tokens", doc="Columns of the logits matrix.")
    context_len: int = arg(unit="tokens", doc="Valid keys of the longest row.")
    block_size: int = arg(unit="tokens", doc="Keys per candidate block.")
    candidate_blocks: int = arg(unit="blocks", doc="Block numbers per row, -1 padded.")
    logits_dtype: DType = arg(doc="Element type of the logits.")
    span_mode: str = arg(
        doc="uniform: every row holds context_len keys (decode). single_causal_tail: "
        "the rows are the last queries of one context, each one key longer than the "
        "row before it, and context_len = num_keys (prefill)."
    )


DOC = KernelDoc(
    title="Indexer candidate block mask",
    summary="Overwrite every indexer logit outside the row's candidate blocks with -inf.",
    description=(
        "The candidate source layer left each row a list of block numbers. This call "
        "marks them in a byte per block and then sets every logit outside the marked "
        "blocks, or outside the row's keys, to -inf, so the token top-k that follows "
        "only finds candidates."
    ),
    category="Attention",
    subcategory="DSA",
    formula=("bytes = 4 · num_queries · (num_keys + candidate_blocks)",),
    default_metric="time_ms",
    method=CUPTI_METHOD + " Both launches count. The mask is checked on three rows first.",
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        supports=BackendSupport(compute=frozenset({DType.FP32})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.candidate_blocks_vllm",
            function_name="profile_candidate_block_mask_vllm_triton",
        ),
        table_name=KIND,
        args_schema=CandidateBlockMaskArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's Triton candidate flags and logits mask (two launches).",
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/"
            "attention/dsa/candidate_blocks.py",
        ),
    )
)
