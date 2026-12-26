"""MiniMax's official MSA v2 Q4KV4 block indexer on its own key.

``inference.msa_v2.indexer.BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")``
(github.com/MiniMax-AI/MSA ``nv_dev``) selects the top-128 16-token blocks of
every query row from 4:1 pooled index keys. Its key (also run by
``persistent_tiles``):

- format ``nvfp4_e2m1``: E2M1 with one E4M3 scale per 16 elements, 72 bytes a
  key;
- ``page_size`` 32 keys: 128-token pages (``PAGE_SIZE``);
- forced blocks: the first block and the last 9 (the M4 checkpoint's
  ``sparse_init_block=1`` / ``sparse_local_block=9``, the wrapper's defaults);
- Q: BF16 index Q is quantized to NVFP4 inside the score kernel. It cannot be
  run apart, so the timed call includes it (the sim's official format prices
  no separate Q quantization).

It serves both selection kinds through the one official entry, which
takes any query length ("decode, verify, extend and prefill"):

- ``fused_block_indexer_decode``: ``batch_size`` requests of ``next_n`` rows;
- ``fused_block_indexer_prefill``: one request whose ``num_queries`` rows are
  the causal tail of ``context_len`` (a prefill chunk after its prefix). The
  plan's row windows, the Q4KV4 query-class split (more than 16 rows per
  request is the prefill class) and the default 1 GiB score budget are the
  wrapper's own, as in serving.

Operands are random codes with bounded E4M3 scales (as ``persistent_tiles``),
a random physical page order per request, all requests at the same final
``context_len`` with their rows as its causal tail. Selection is checked
against the vendor's oracle (``tests.inference.msa_v2.unified.indexer_oracle``)
for requests {0, mid, last}, or for a sample of a prefill chunk's rows. The
plan's ``max_kv_len`` is the context rounded up to whole pages (as the
vendor's harness), not a deployment's longest context, so the key stays
geometry only. ``plan()`` is outside timing.
"""

from __future__ import annotations

import math

PAGE_TOKENS = 128
KEYS_PER_PAGE = 32
INIT_BLOCKS = 1
LOCAL_BLOCKS = 9


def operands(batch_size, context_len, next_n, seed=419):
    import torch

    pages = math.ceil(context_len / PAGE_TOKENS)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((batch_size * next_n, 16, 128), generator=gen, device="cuda").to(torch.bfloat16)
    k_cache = torch.randint(
        0, 256, (pages * batch_size, KEYS_PER_PAGE, 64), generator=gen, device="cuda", dtype=torch.uint8
    )
    # E4M3 0x30..0x40 = 0.5 .. 2.0: finite, normal, positive group scales.
    k_scale = torch.randint(
        0x30, 0x41, (pages * batch_size, 2, KEYS_PER_PAGE, 4), generator=gen, device="cuda", dtype=torch.uint8
    )
    page_table = torch.randperm(
        pages * batch_size, generator=gen, device="cuda", dtype=torch.int32
    ).view(batch_size, pages)
    seq_lens = torch.full((batch_size,), context_len, dtype=torch.int32, device="cuda")
    cu_q = torch.arange(batch_size + 1, dtype=torch.int32) * next_n
    return q, k_cache, k_scale, page_table, seq_lens, cu_q


def visible_blocks(context_len, next_n, block_size=16):
    """Blocks row r of a request sees: its causal length rounded up to blocks."""
    return [math.ceil((context_len - next_n + 1 + r) / block_size) for r in range(next_n)]


def check(data, topk_indices, topk_length, context_len, next_n, requests, capacity, rows=None):
    """Vendor oracle on the given requests; returns rows whose set differs within tolerance.

    ``rows`` (default: all ``next_n``) are the row offsets checked within each
    request; rows are independent given their visible blocks, so a sample of a
    long prefill tail is checked as one request of just those rows.
    """
    from dataclasses import dataclass

    import torch
    from tests.inference.msa_v2.unified.caches import IndexCache
    from tests.inference.msa_v2.unified.indexer_oracle import (
        check_selection_against_reference,
        check_selection_structure,
        indexer_reference,
    )

    q, k_cache, k_scale, page_table, _, _ = data
    rows = list(range(next_n)) if rows is None else sorted(set(rows))

    @dataclass(frozen=True)
    class Rows:
        visible_blocks: torch.Tensor

    @dataclass(frozen=True)
    class Step:
        max_kv_len: int
        total_q: int
        cu_seqlens_q: torch.Tensor
        page_table: torch.Tensor
        rows: Rows

    picked = torch.tensor([b * next_n + r for b in requests for r in rows], device="cuda")
    tail = visible_blocks(context_len, next_n)
    visible = torch.tensor([tail[r] for r in rows] * len(requests), dtype=torch.int32, device="cuda")
    step = Step(
        capacity,
        len(picked),
        torch.arange(len(requests) + 1, dtype=torch.int32) * len(rows),
        page_table[torch.tensor(requests, device="cuda")].contiguous(),
        Rows(visible),
    )
    cache = IndexCache(k_cache=k_cache, k_scale=k_scale, scale_order="split", layout="paged",
                       storage=(k_cache, k_scale))
    ref = indexer_reference(q[picked], cache, step, max_kv_len=capacity,
                            init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS)
    ids, lengths = topk_indices[:, picked], topk_length[:, picked]
    check_selection_structure(ids, lengths, visible)
    return check_selection_against_reference(ids, ref)


def _check_geometry(num_heads, head_dim, compress_ratio, block_size, page_size, top_k, dtype):
    from profiling.db.args import DType
    from profiling.runners.exceptions import ProfilerNotImplemented

    if (num_heads, head_dim, compress_ratio, block_size, top_k) != (16, 128, 4, 16, 128):
        raise ProfilerNotImplemented("the official indexer runs 16x128 index heads, 4:1 keys, 16-token blocks, top-128")
    if DType.from_value(dtype) != DType.NVFP4_E2M1 or page_size != KEYS_PER_PAGE:
        raise ProfilerNotImplemented("the official indexer keys NVFP4 in 128-token (32-key) pages")


def _profile(batch_size, context_len, next_n, num_heads, head_dim, compress_ratio, block_size, top_k, rows=None):
    from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper

    from profiling.profilers.energy import Energy
    from profiling.profilers.timer import Timer
    from profiling.runners.metrics import ComputeMetrics

    data = operands(batch_size, context_len, next_n)
    q, k_cache, k_scale, page_table, seq_lens, cu_q = data
    wrapper = BatchIndexerWithPagedKVCacheWrapper(
        kv_format="q4kv4", init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS
    )
    # The plan's capacity, the context rounded up to whole pages (as the vendor's harness).
    capacity = page_table.shape[1] * PAGE_TOKENS
    wrapper.plan(cu_q, seq_lens, page_table, max_kv_len=capacity)

    def run():
        return wrapper.run(q, k_cache, k_scale)

    topk_indices, topk_length = run()
    requests = sorted({0, batch_size // 2, batch_size - 1})
    check(data, topk_indices, topk_length, context_len, next_n, requests, capacity, rows)
    # The score GEMM releases its PDL dependents at kernel start and the TopK kernel
    # (use_pdl) then waits on the GEMM grid: their CUPTI intervals overlap, so the
    # call is timed by the union of kernel intervals, not their sum.
    time_ms = Timer.cupti(run, clear_l2_bytes=256 << 20, warmup=2, interval_union=True)
    if context_len <= block_size * top_k:
        # Every visible block is selected; the wrapper does not score these rows.
        bytes_read = batch_size * next_n * 4
        flops = 0
    else:
        key_bytes = 64 + 8
        bytes_read = batch_size * (
            math.ceil(context_len / PAGE_TOKENS) * KEYS_PER_PAGE * key_bytes + next_n * 16 * 128 * 2
        )
        valid_keys = sum(max(1, context_len - r) // compress_ratio for r in range(next_n))
        flops = 2 * batch_size * num_heads * head_dim * valid_keys
    bytes_accessed = bytes_read + batch_size * next_n * 128 * 4
    return ComputeMetrics(
        time_ms=time_ms,
        energy_j=Energy.perf(run, per_iter_time_ms=time_ms),
        tflops=flops / (time_ms * 1e9),
        memory_bandwidth_gbps=bytes_accessed / (time_ms * 1e6),
    )


def profile_msa2_official_q4kv4(
    batch_size,
    context_len,
    next_n,
    num_heads,
    head_dim,
    compress_ratio,
    block_size,
    page_size,
    top_k,
    dtype,
):
    """``fused_block_indexer_decode``: ``batch_size`` requests of ``next_n`` verify rows."""
    from profiling.runners.exceptions import ProfilerNotImplemented

    _check_geometry(num_heads, head_dim, compress_ratio, block_size, page_size, top_k, dtype)
    if not 1 <= next_n <= 9:
        raise ProfilerNotImplemented("the decode key takes one through nine rows")
    if batch_size < 1 or not next_n <= context_len <= 1 << 20:
        raise ProfilerNotImplemented("every row needs its own causal position, at most 1M tokens")
    return _profile(batch_size, context_len, next_n, num_heads, head_dim, compress_ratio, block_size, top_k)


def profile_msa2_official_q4kv4_prefill(
    num_queries,
    context_len,
    num_heads,
    head_dim,
    compress_ratio,
    block_size,
    page_size,
    top_k,
    dtype,
):
    """``fused_block_indexer_prefill``: one request's ``num_queries``-row causal tail."""
    from profiling.runners.exceptions import ProfilerNotImplemented

    _check_geometry(num_heads, head_dim, compress_ratio, block_size, page_size, top_k, dtype)
    if not 1 <= num_queries <= context_len <= 1 << 20:
        raise ProfilerNotImplemented("prefill rows are a causal tail of at most 1M context tokens")
    # The rows persistent_tiles checks (the oracle scores every checked row).
    rows = None
    if num_queries > 9:
        rows = [0, 1, 7, 8, num_queries // 3, num_queries // 2, num_queries - 1]
    return _profile(1, context_len, num_queries, num_heads, head_dim, compress_ratio, block_size, top_k, rows)
