"""Decode scores of a DSA indexer that caches one key per pool of tokens.

Each of a request's ``next_n`` decode or verify rows scores the pools that end before its
own: per head the ReLU of the query-key dot product, weighted by head, summed, and
multiplied by the key's scale. Keys stay in the paged index cache. A length-aware top-k
(``dsa_persistent_topk_decode``) reads the scores.

Not ``sparse_indexer_logits_decode``: its scores have no head weight and no key scale, and
its launch covers the padded width of the score matrix.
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

KIND = "dsa_pooled_logits_decode"


@dataclass(frozen=True)
class DsaPooledLogitsDecodeArgs(KernelArgs):
    batch_size: int = arg(unit="requests", doc="Requests decoded together.")
    prefix_len: int = arg(unit="tokens", doc="Tokens of each request before this step's rows.")
    next_n: int = arg(unit="tokens", doc="Query rows per request (1 + speculative tokens).")
    num_heads: int = arg(unit="heads", doc="Indexer query heads.")
    head_dim: int = arg(unit="elements", doc="Width of each query head and key.")
    pool_size: int = arg(unit="tokens", doc="Consecutive tokens one cached key stands for.")
    dtype: DType = arg(doc="Element type of the queries and the cached keys (they match).")


DOC = KernelDoc(
    title="Pooled-key decode logits",
    summary="Score decode rows against the pooled index keys of the tokens before them.",
    description=(
        "Row j of a request stands at position prefix_len + j and scores the first "
        "(prefix_len + j) // pool_size keys. The kernel walks only those: the padded width of "
        "the score matrix, which a CUDA graph sets from the longest context it serves, adds "
        "nothing (B200, 32,768 against 262,144 columns: within 0.3% from 8 rows at 33,192 "
        "tokens to 128 rows at 50,000), so it is no argument and the runner uses 262,144. "
        "Every request of the batch has the same prefix, and its pages of keys are scattered."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "logit[r, c] = scale[c] · Σₕ weight[r, h] · ReLU(q[r, h] · key[c])",
        "K = prefix_len // pool_size; rows = batch_size · next_n",
        "GB/s = [(batch_size · K + rows · num_heads) · (head_dim + 4) + 4 · rows · K] / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} One launch. The score counts and three rows are checked against "
        "PyTorch first."
    ),
    caveats=(
        "GB/s counts each key once per request and the valid scores written.",
        "Below 64 rows each row reads its keys again; from 64 rows on, 8 rows share a tile.",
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
            function_name="profile_dsa_pooled_logits_decode_sglang_triton",
        ),
        table_name=KIND,
        args_schema=DsaPooledLogitsDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary=(
                "SGLang's indexpool_logits with per-row lengths: _logits_kernel below 64 rows, "
                "_logits_rows_kernel from 64 on."
            ),
        ),
    )
)

__all__ = ["KIND", "DsaPooledLogitsDecodeArgs"]
