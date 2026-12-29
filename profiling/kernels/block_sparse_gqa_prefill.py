"""Sparse grouped-query attention of prefill rows, neighbouring rows sharing a tile.

An indexer has chosen ``block_topk`` blocks of ``block_size`` tokens for every
row. The rows of a request are cut into groups of ``group_size``; each group is
one tile that reads the union of its rows' blocks once and masks, per row, the
blocks the row did not choose. The more neighbouring rows agree, the smaller the
union.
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

KIND = "block_sparse_gqa_prefill"


@dataclass(frozen=True)
class BlockSparseGqaPrefillArgs(KernelArgs):
    num_rows: int = arg(unit="tokens", doc="Prefill rows attended in the call.")
    context_len: int = arg(
        unit="tokens",
        doc=(
            "Tokens the last row of a request sees. Rows past it belong to further "
            "requests of that length, each a whole prompt."
        ),
    )
    num_q_heads: int = arg(unit="heads", doc="Query heads, each with a gate head.")
    num_kv_heads: int = arg(unit="heads", doc="K/V heads, each shared by a query group.")
    head_dim: int = arg(unit="elements", doc="Width of each query, key and value head.")
    block_topk: int = arg(unit="blocks", doc="Blocks selected per row.")
    block_size: int = arg(unit="tokens", doc="Consecutive tokens of one block.")
    group_size: int = arg(unit="tokens", doc="Neighbouring rows of a request per tile.")
    q_dtype: DType = arg(doc="Element type of the queries; the gate and output are BF16.")
    kv_dtype: DType = arg(doc="Element type of the paged K/V cache.")


DOC = KernelDoc(
    title="Block-sparse GQA prefill",
    summary=(
        "Attend prefill rows to their indexer-selected blocks, groups of neighbouring "
        "rows reading the union of their blocks once, and apply the output gate."
    ),
    description=(
        "Rows are the last num_rows tokens of one prompt of context_len tokens, or, "
        "when there are more rows than that, whole prompts of context_len tokens. A "
        "row at position p sees ⌊(p + 1) / block_size⌋ complete blocks, attends at "
        "most block_topk of them, and the tokens of its own open block up to itself."
    ),
    category="Attention",
    subcategory="Sparse GQA",
    formula=(
        "S_p = min(⌊(p + 1) / b⌋, k) · b + (p + 1) mod b: tokens attended at position p",
        "out = BF16(softmax(q·Kₛᵀ/√d)·Vₛ) · sigmoid(gate)",
        "TFLOPS = 4 · num_q_heads · head_dim · Σ_p S_p / time",
        "GB/s = Σ_p S_p · num_kv_heads · 2 · head_dim · bytes(kv) / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Every launch of the call counts: the zeroing of each request's "
        "partial tail block, the attention and the gate."
    ),
    caveats=(
        "The time depends on how many blocks the rows of a group share. The selections are "
        "one layer's on one real prompt, the closest to the mean over 12 layers and 4 prompts "
        "in distinct blocks per 8 rows (0.94x to 1.10x of it over the recorded contexts).",
        "Summed over the 12 layers of one model, these selections are 0 to 2% off the mean of "
        "the 4 prompts and -10% to +17% off a single prompt.",
        "GB/s counts each row's K/V once, though a group reads a shared block once.",
    ),
    reference="profiling.runners.attention.sparse_gqa_paged_attention_reference",
)


# FlashInfer plans this geometry on the SM10x family only (vLLM
# ops/qsa_flashinfer.py `is_flashinfer_qsa_supported`).
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_prims_ts",
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP8_E4M3}),
            kv=frozenset({DType.BF16, DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.block_sparse_gqa_prefill_flashinfer",
            function_name="profile_block_sparse_gqa_prefill_flashinfer_prims_ts",
        ),
        table_name=KIND,
        args_schema=BlockSparseGqaPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer's QTokenKvBlockSparsePagedTSWrapper as vLLM calls it: the "
                "tail zeroing before it and the gate after it included."
            ),
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py",
        ),
    )
)

__all__ = ["KIND", "BlockSparseGqaPrefillArgs"]
