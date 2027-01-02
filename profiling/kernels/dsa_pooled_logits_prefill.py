"""Prefill scores of a DSA indexer that caches one key per pool of tokens.

One sequence's chunk of ``num_queries`` tokens after ``prefix_len`` cached ones: each row
scores the pools that end before its own, and every later column of the score matrix is set
to -inf. The framework cuts the rows into pieces whose FP32 scores fit 512 MiB; every
launch counts. The top-k of each piece is ``logits_topk``.

Not ``sparse_indexer_logits_prefill``: its scores have no head weight and no key scale. Not
``dsa_compressed_mqa_logits_prefill``: it reads keys gathered into one contiguous block,
and the batching of its calls is part of its arguments.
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

KIND = "dsa_pooled_logits_prefill"


@dataclass(frozen=True)
class DsaPooledLogitsPrefillArgs(KernelArgs):
    num_queries: int = arg(unit="tokens", doc="New tokens of the sequence in this step.")
    prefix_len: int = arg(unit="tokens", doc="Tokens of the sequence already cached.")
    num_heads: int = arg(unit="heads", doc="Indexer query heads.")
    head_dim: int = arg(unit="elements", doc="Width of each query head and key.")
    pool_size: int = arg(unit="tokens", doc="Consecutive tokens one cached key stands for.")
    dtype: DType = arg(doc="Element type of the queries and the cached keys (they match).")


DOC = KernelDoc(
    title="Pooled-key prefill logits",
    summary="Score a prefill chunk's rows against the pooled index keys before each of them.",
    description=(
        "Row i stands at position prefix_len + i and scores the first (prefix_len + i) // "
        "pool_size keys. The score matrix is W columns wide: the keys before the last row's "
        "pool, rounded up to 128. Rows run in pieces of ⌊512 MiB / 4W⌋, one launch each. "
        "Pages of keys are scattered."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "logit[i, c] = scale[c] · Σₕ weight[i, h] · ReLU(q[i, h] · key[c]), or -inf from "
        "c = (prefix_len + i) // pool_size on",
        "W = ⌈max((prefix_len + num_queries − 1) // pool_size, 1) / 128⌉ · 128",
        "GB/s = [(W + num_queries · num_heads) · (head_dim + 4) + 4 · num_queries · W] / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Every launch of the chunk counts. In the last piece the -inf columns "
        "and the scores of three rows are checked against PyTorch first."
    ),
    caveats=(
        "One sequence per call; a step with several prefill sequences is several calls.",
        "GB/s counts each key once; every 8 rows read the keys again.",
    ),
    reference="profiling.runners.attention.dsa_pooled_index_sglang_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_triton",
        # Triton lowers the fp8 dot on SM89+.
        supports=BackendSupport(compute=frozenset({DType.FP8_E4M3}), min_compute_capability=(8, 9)),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.dsa_pooled_index_sglang",
            function_name="profile_dsa_pooled_logits_prefill_sglang_triton",
        ),
        table_name=KIND,
        args_schema=DsaPooledLogitsPrefillArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary=(
                "SGLang's indexpool_logits without lengths, once per piece: _logits_rows_kernel "
                "from 64 rows on, _logits_kernel below."
            ),
        ),
    )
)

__all__ = ["KIND", "DsaPooledLogitsPrefillArgs"]
