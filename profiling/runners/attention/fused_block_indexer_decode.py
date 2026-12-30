"""``persistent_tiles``: persistent paged block selection on the official MSA v2 key.

The scorer and selector live in ``block_indexer_q4``: NVFP4 keys (E4M3 scale per 16)
in 32-key (128-token) pages, BF16 index Q quantized inside the timed call, FP32
block scores, forced first + last 9 blocks. Selection is checked against the
ported vendor oracle (``block_indexer_q4.reference``) outside timing.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

PAGE_TOKENS = 128
KEYS_PER_PAGE = 32


def q4_operands(batch_size, context_len, next_n, seed=419):
    """The official Q4KV4 key (as the msa2 runner's generator): BF16 Q, random E2M1 codes,
    E4M3 group scales 0.5..2, a random physical page order per request."""
    import torch

    pages = -(-context_len // PAGE_TOKENS)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((batch_size * next_n, 16, 128), generator=gen, device="cuda").to(torch.bfloat16)
    k_cache = torch.randint(
        0,
        256,
        (pages * batch_size, KEYS_PER_PAGE, 64),
        generator=gen,
        device="cuda",
        dtype=torch.uint8,
    )
    k_scale = torch.randint(
        0x30,
        0x41,
        (pages * batch_size, 2, KEYS_PER_PAGE, 4),
        generator=gen,
        device="cuda",
        dtype=torch.uint8,
    )
    table = torch.randperm(
        pages * batch_size, generator=gen, device="cuda", dtype=torch.int32
    ).view(batch_size, pages)
    # ends[b, r] is the original-token length including the query at r. A context
    # shorter than the rows repeats its first position (the grid's context-1 cell).
    tail = torch.arange(1 - next_n, 1, dtype=torch.int32, device="cuda") + context_len
    ends = tail.clamp_min(1).repeat(batch_size, 1)
    out = torch.empty((batch_size, next_n, 128), dtype=torch.int32, device="cuda")
    return q, k_cache, k_scale, table, ends, out


def _profile(
    prefill,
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
    import torch

    from .block_indexer_q4 import PreparedQ4Indexer, score_scale
    from .block_indexer_q4.reference import check_rows

    if (num_heads, head_dim, compress_ratio, block_size, top_k) != (16, 128, 4, 16, 128):
        raise ProfilerNotImplemented("runs 16x128 index heads, 4:1 keys, 16-token blocks, top-128")
    if DType.from_value(dtype) != DType.NVFP4_E2M1 or page_size != KEYS_PER_PAGE:
        raise ProfilerNotImplemented("runs the official NVFP4 key in 128-token (32-key) pages")
    if not prefill and not 1 <= next_n <= 9:
        raise ProfilerNotImplemented("the decode key takes one through nine rows per request")
    if batch_size < 1 or not 1 <= context_len <= 1 << 20:
        raise ValueError("expected a positive batch and at most 1M original context tokens")
    q, k_cache, k_scale, table, ends, out = q4_operands(batch_size, context_len, next_n)
    run = PreparedQ4Indexer(q, k_cache, k_scale, table, ends, out, context_len)
    run()
    # The official kernel's acceptance (vendor oracle, ported): every row of requests
    # {0, mid, last}, or a sample of a prefill chunk's rows.
    rows = (
        list(range(next_n))
        if next_n <= 9
        else sorted({0, 1, 7, 8, next_n // 3, next_n // 2, next_n - 1})
    )
    picked = torch.tensor(rows, dtype=torch.long, device=q.device)
    for b in sorted({0, batch_size // 2, batch_size - 1}):
        check_rows(
            q[b * next_n + picked],
            k_cache,
            k_scale,
            table[b],
            ends[b, picked],
            out[b, picked],
            score_scale(),
        )
    time_ms = Timer.cupti(run, clear_l2_bytes=256 << 20, warmup=2)
    if context_len <= block_size * top_k:
        # Every visible block is selected: no scoring.
        bytes_read = batch_size * next_n * 4
        flops = 0
    else:
        bytes_read = batch_size * (
            -(-context_len // PAGE_TOKENS) * KEYS_PER_PAGE * 72 + next_n * 16 * 128 * 2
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


def profile_persistent_tiles(**kwargs):
    return _profile(False, **kwargs)


def profile_persistent_prefill(num_queries, context_len, **kwargs):
    if not 1 <= num_queries <= context_len:
        raise ValueError("prefill queries must be a causal tail of the context")
    return _profile(True, batch_size=1, next_n=num_queries, context_len=context_len, **kwargs)
