"""One sparse-attention index layer's whole decode selection on a dense score matrix.

An index layer scores every compressed key a query row can see and hands its
attention the cache slots of the best ones. Engines without a paged scorer for the
device build a ``[rows, capacity]`` matrix instead: a slot table, the scores, and
``torch.topk``, all as wide as the request-to-token table however short the live
contexts are. The slot table and the top-k cost several times the scoring, so the
scoring launch alone (``sparse_indexer_logits_decode``) does not price the layer.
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

KIND = "dense_indexer_select_decode"


@dataclass(frozen=True)
class DenseIndexerSelectDecodeArgs(KernelArgs):
    batch_size: int = arg(unit="requests", doc="Requests decoded together.")
    next_n: int = arg(unit="tokens", doc="Query rows per request (1 + speculative tokens).")
    context_len: int = arg(
        unit="tokens", doc="Tokens up to and including each request's last query row."
    )
    context_capacity: int = arg(
        unit="tokens",
        doc=(
            "Columns of the engine's request-to-token table, set by its maximum context "
            "length. The score matrix is context_capacity // compress_ratio wide."
        ),
    )
    num_heads: int = arg(unit="heads", doc="Index query heads.")
    head_dim: int = arg(unit="elements", doc="Width of each index query head and key.")
    compress_ratio: int = arg(unit="tokens", doc="Tokens per compressed key.")
    top_k: int = arg(unit="keys", doc="Compressed keys selected per row.")
    candidate_blocks: int = arg(unit="blocks", doc="Blocks a publishing layer keeps per row.")
    block_size: int = arg(unit="keys", doc="Compressed keys per candidate block.")
    selection: str = arg(
        doc=(
            "all_keys: top-k over every visible key. publish_blocks: the same, and each "
            "row's best blocks for later layers. within_blocks: top-k inside the "
            "published blocks only."
        )
    )
    dtype: DType = arg(doc="Storage format of the cached index keys.")


DOC = KernelDoc(
    title="Dense-matrix indexer selection (decode)",
    summary="Score every visible compressed key and write each decode row's top-k cache slots.",
    description=(
        "The call applies RoPE and FP4 rounding to the projected index queries, maps every "
        "column of the score matrix to a cache slot, scores the columns, selects, and writes "
        "the selected slots. The slot table and the selection span the whole capacity; only "
        "the scoring launch skips columns past a row's context. The two projections before "
        "it (queries and head weights) are GEMMs and separate kinds."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "score[r, c] = Σₕ w[r, h] · ReLU(q[r, h] · key[c]), c < visible keys of row r",
        "K = context_len // compress_ratio; R = batch_size · next_n",
        "TFLOPS = 2 · R · num_heads · head_dim · K / time",
        "GB/s = [68 · batch_size · K + 4 · R · (context_capacity // compress_ratio)] / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Every launch of the call counts. Sampled rows are first checked "
        "against an FP32 PyTorch reference."
    ),
    caveats=(
        "Every request of the batch has the same context_len.",
        "GB/s counts the keys once per request and the FP32 scores once; the int64 slot "
        "table, which moves more bytes than both, is left out.",
    ),
    reference="profiling.runners.attention.dense_indexer_select_reference",
)


# What SGLang runs on compute capability 12.x. Its other scorers do not exist there:
# DeepGEMM's needs SM10x (v41_indexer/__init__.py is_sm100, `current_arch().is_sm(10)`),
# the Triton paged one SM90 (v41_indexer/scoring.py decode_scores, `paged = is_sm90`),
# and DeepSelect SM90 or SM10x (kernels/ops/attention/deep_select.py
# SUPPORTED_CUDA_ARCHS), so the top-k is torch's. The path itself also runs on SM10x,
# where the engine would not choose it.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_torch_topk",
        supports=BackendSupport(compute=frozenset({DType.MXFP4_E2M1})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dense_indexer_select_sglang",
            function_name="profile_dense_indexer_select_decode_sglang_torch_topk",
        ),
        table_name=KIND,
        args_schema=DenseIndexerSelectDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's dense-blocks indexer: torch slot table, one Triton FP4 scoring "
                "launch, torch.topk and block selection. SGLang's path on SM120."
            ),
            url=(
                "https://github.com/sgl-project/sglang/tree/"
                "9d547e19ff519f0d1b964b0b1c014d98dc65caf4/python/sglang/srt/layers/attention/"
                "dsv4/v41_indexer"
            ),
        ),
    )
)

__all__ = ["KIND", "DenseIndexerSelectDecodeArgs"]
