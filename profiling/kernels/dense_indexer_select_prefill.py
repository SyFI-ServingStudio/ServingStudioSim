"""One sparse-attention index layer's prefill selection, for one request of the batch.

The prefill form of ``dense_indexer_select_decode``. The engine loops over the requests,
so a batch costs the sum of its requests' rows. Each request's keys are dequantized to
BF16 and multiplied in torch, a chunk of query rows at a time; the elementwise steps on
the ``[rows, heads, keys]`` products cost several times the GEMM.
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

KIND = "dense_indexer_select_prefill"


@dataclass(frozen=True)
class DenseIndexerSelectPrefillArgs(KernelArgs):
    num_queries: int = arg(
        unit="tokens", doc="Query rows of the request in this chunk, its newest tokens."
    )
    context_len: int = arg(
        unit="tokens", doc="Tokens of the request up to and including the last query row."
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
    title="Dense-matrix indexer selection (prefill)",
    summary="Score a request's compressed keys and write each prefill row's top-k cache slots.",
    description=(
        "The call applies RoPE and FP4 rounding to the projected index queries, dequantizes "
        "the request's keys to BF16, scores the query rows in chunks bounded by the memory "
        "of the per-head products, selects, and writes the selected slots. The two "
        "projections before it (queries and head weights) are GEMMs and separate kinds."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "score[r, c] = Σₕ w[r, h] · ReLU(q[r, h] · key[c]), c < visible keys of row r",
        "K = context_len // compress_ratio; R = num_queries",
        "TFLOPS = 2 · num_heads · head_dim · Σᵣ (visible keys of row r) / time",
        "GB/s = (68 · K + 4 · R · K) / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Every launch of the call counts. Sampled rows are first checked "
        "against an FP32 PyTorch reference."
    ),
    caveats=(
        "One request; the engine runs the requests of a batch one after another.",
        "The gather of the requests' cache slots runs once per batch and compression ratio, "
        "not per layer, and has no row anywhere. On B200 it takes 34 us at 2,048 context "
        "tokens, 49 us at 65,536 and 213 us at 1,048,576 (ratio 1), below 0.1% of the GPU "
        "time of a 2,048-row prefill step.",
        "GB/s counts the packed keys and the FP32 scores once; the BF16 per-head products, "
        "which move more bytes than both, are left out.",
    ),
    reference="profiling.runners.attention.dense_indexer_select_reference",
)


# SGLang takes the torch path unless DeepGEMM's dense FP4 scorer exists, which needs
# SM10x (v41_indexer/__init__.py _use_deep_gemm_prefill).
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_torch_topk",
        supports=BackendSupport(compute=frozenset({DType.MXFP4_E2M1})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dense_indexer_select_sglang",
            function_name="profile_dense_indexer_select_prefill_sglang_torch_topk",
        ),
        table_name=KIND,
        args_schema=DenseIndexerSelectPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's dense-blocks indexer: torch dequantization, einsum scores, "
                "torch.topk and block selection. SGLang's path on SM120."
            ),
            url=(
                "https://github.com/sgl-project/sglang/tree/"
                "9d547e19ff519f0d1b964b0b1c014d98dc65caf4/python/sglang/srt/layers/attention/"
                "dsv4/v41_indexer"
            ),
        ),
    )
)

__all__ = ["KIND", "DenseIndexerSelectPrefillArgs"]
