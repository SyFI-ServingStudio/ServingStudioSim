"""Shared-K/V q/k norm, RoPE, fp8 query and KV-cache write, plus the pooled index-key write, in one launch.

The attention prologue of an MQA layer whose every token caches one shared K/V vector and whose block-sparse
indexer pools its keys (a learned-query softmax over every few rows). One launch takes the packed projection output of every
row of the step (``[T, (Hq + 1) * head_dim + ... + index_head_dim]``: the queries, the one shared K/V vector, the
index query and the index key) and:

- main branch, per row and head, the shared-K/V form of ``qk_norm_rope_fp8_kv_write``: per-head RMSNorm, NeoX
  RoPE on the leading ``rope_dim`` elements, the queries as fp8 (static scale), the shared vector as fp8 into the
  ``page_size``-token paged cache;
- index branch, per request: the index key of every row is RMS-normalized with a Gemma weight (``1 + gamma``) and
  rotated (NeoX, leading ``index_rope_dim``); every ``index_block_tokens``-token block the launch completes is
  pooled into ``index_block_tokens / index_pool_tokens`` keys (softmax over each ``index_pool_tokens`` rows of
  ``<k, u> / sqrt(index_head_dim)``, one bf16 rounding) and stored as NVFP4 (E2M1, E4M3 scale per 16) into a
  paged index cache of ``index_page_tokens``-token pages; the rows of the request's open block go to its 32-row
  bf16 ring for the next launch. Decode/verify requests and prefill pieces are both handled in the same launch.

It replaces three leaves of the unfused path: ``qk_norm_rope_fp8_kv_write`` (shared-K/V form), the indexer's
key compression (``compress_state_prefill`` / the decode compressor placeholder) and its index-cache store
(``fused_norm_rope_cast``, ``output = cache``). In the simulator the fused leaf is named after this kind
(``qk_norm_rope_fp8_kv_write_pooled_index``).

Rows per request: the launch's ``num_tokens`` rows split over ``num_requests`` requests as evenly as possible
(the index branch's cost depends on how many requests there are, whether a request has more than 16 rows, and
whether the launch completes an index block, not on which request holds which rows). With fewer than 16 rows per
request the row is the expected cost over where the pasts sit in their blocks (see the caveats).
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

KIND = "qk_norm_rope_fp8_kv_write_pooled_index"


@dataclass(frozen=True)
class QkNormRopeFp8KvWritePooledIndexArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows of the packed projection output (every request of the launch).")
    num_requests: int = arg(
        unit="requests",
        doc="Requests (decode/verify requests and prefill pieces) the rows belong to; each writes its own index keys.",
    )
    num_qo_heads: int = arg(unit="heads", doc="Query heads per row.")
    head_dim: int = arg(unit="elements", doc="Elements per query head and of the shared K/V vector.")
    rope_dim: int = arg(unit="elements", doc="Leading elements of each head NeoX RoPE rotates.")
    page_size: int = arg(unit="tokens", doc="Tokens per KV-cache page.")
    input_dtype: DType = arg(doc="Element type of the packed projection output.")
    kv_dtype: DType = arg(doc="Element type of the query output and the KV cache.")
    index_head_dim: int = arg(unit="elements", doc="Elements of the index key.")
    index_rope_dim: int = arg(unit="elements", doc="Leading elements of the index key NeoX RoPE rotates.")
    index_pool_tokens: int = arg(unit="tokens", doc="Rows pooled into one stored index key.")
    index_block_tokens: int = arg(
        unit="tokens", doc="Tokens of a selection block; its pooled keys are stored when the block completes."
    )
    index_page_tokens: int = arg(unit="tokens", doc="Tokens per index-cache page.")
    index_dtype: DType = arg(doc="Element format of the stored index keys.")


DOC = KernelDoc(
    title="Q/K norm, RoPE, fp8 KV write and pooled index keys",
    summary=(
        "One launch for an MQA layer's attention prologue: normalize, rotate and quantize queries and the shared "
        "K/V vector into the paged cache, and pool and store the indexer's keys."
    ),
    description=(
        "Between the qkv/index projection and the sparse attention of a shared-K/V MQA layer with a pooled-key "
        "block indexer, one launch runs the q/k glue and the index-key path: per-head RMSNorm, "
        "partial NeoX RoPE, fp8 query and fp8 shared-vector cache write; index-key RMSNorm (Gemma weight) and "
        "RoPE, softmax pooling of every 4 rows and the NVFP4 store of each completed block's keys. Index blocks "
        "come first in the grid and run beside the main-branch blocks. The simulator leaf of this kind is named "
        "qk_norm_rope_fp8_kv_write_pooled_index."
    ),
    category="Attention",
    subcategory="Sparse GQA",
    formula=(
        "q' = fp8(RoPE(RMSNorm(q))), c' = fp8(RoPE(RMSNorm(c))) into the cache",
        "k_idx = RoPE(RMSNorm_gemma(k)); key_w = nvfp4(sum_j softmax_j(<k_j, u> / sqrt(d)) k_j) per 4 rows",
        "GB/s = num_tokens · ((Hq + 1) · head_dim · 3 + index_head_dim · 2) / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Before timing, the query fp8 codes and cache bytes are compared with the "
        "triton_shared_kv backend of qk_norm_rope_fp8_kv_write on the same inputs, and the index ring rows, NVFP4 "
        "codes and scales with an unfused torch reference. The two main branches sum each RMSNorm row in a "
        "different order, so the bf16 normalized value can land one bf16 step apart: a code near a rounding "
        "midpoint moves one fp8 step, and in the RoPE dims, where x1·cos − x2·sin cancels to a small output, "
        "several steps (triton_shared_kv differs from torch at the same rates). Rule, per output (query, cache): "
        "at most 1e-5 of codes differ, each by one fp8 step (two below the normal range); in the RoPE dims a "
        "code may differ by more steps if it is at most 2^-5 away, and such codes are at most max(1, 1e-7 of the "
        "output's codes) and at most max(1, 1e-7 of the launch's codes) (query and cache together)."
    ),
    caveats=(
        "Requests split the rows evenly. A launch costs about a microsecond more when a request's rows complete "
        "an index block, which depends on where its past sits in the block. With 16 or more rows per request "
        "every request completes a block and the pasts are spread over every offset. With fewer, the runner "
        "times one placement in which the expected number of requests (rows / 16, at least one) complete a block "
        "and one in which none does, and records the expected cost under uniform pasts: the completing time "
        "weighted by w = 1 - prod(1 - rows_i / 16), the chance that any request completes one.",
        "The index-block map (request and block lane of every index block) is built on the host with the "
        "step's metadata and is not timed.",
        "In-repo CUDA kernel (runners/attention/qk_norm_rope_pooled_index_cuda/); no serving framework ships "
        "this boundary.",
    ),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cuda_one_launch",
        # FFMA2/FMUL2 packed fp32 math (SM100 family), built per device as compute_10Xa.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.qk_norm_rope_pooled_index_cuda",
            function_name="profile_qk_norm_rope_fp8_kv_write_pooled_index_cuda_one_launch",
        ),
        table_name=KIND,
        args_schema=QkNormRopeFp8KvWritePooledIndexArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # torch (cpp_extension + nvcc) and triton for the triton_shared_kv bit-exact check; the same image as
        # the shared-K/V qk backend and the indexer kinds it replaces.
        subprocess_env="deepinfer_env",
        doc=BackendDoc(
            summary=(
                "In-repo CUDA kernel: index blocks first (4 per decode request; per prefill piece one head/tail "
                "block plus one per 4 body windows, a warp per row of each pooled window), then main blocks "
                "(16 lanes per head row, two rows per half-warp)."
            )
        ),
    )
)

__all__ = ["KIND", "QkNormRopeFp8KvWritePooledIndexArgs"]
