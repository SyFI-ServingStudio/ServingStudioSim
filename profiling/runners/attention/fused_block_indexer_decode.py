"""Build page-planar MXFP4 operands and check selection against PyTorch."""

from __future__ import annotations

import math

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.metrics import ComputeMetrics


def operands(batch_size, context_len, next_n, seed=419):
    import torch

    # ends[b, r] is the original-token length including the query at r.
    # A short prefix can repeat its first position during synthetic grid checks.
    pages = max(1, (context_len // 4 + 63) // 64)
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def random(shape, low, high):
        return torch.randint(low, high, shape, generator=gen, device="cuda", dtype=torch.uint8)

    q = random((batch_size, next_n, 16, 64), 0, 256)
    qs = random((batch_size, next_n, 16, 4), 125, 129)
    cache = random((pages * batch_size, 64 * 68), 0, 256)
    cache[:, 4096:] = (cache[:, 4096:] % 4) + 125
    table = torch.randperm(
        pages * batch_size, generator=gen, device="cuda", dtype=torch.int32
    ).view(batch_size, pages)
    tail = torch.arange(1 - next_n, 1, dtype=torch.int32, device="cuda") + context_len
    ends = tail.clamp_min(1).repeat(batch_size, 1)
    out = torch.empty((batch_size, next_n, 128), dtype=torch.int32, device="cuda")
    return q, qs, cache, table, ends, out


def dequant(x, sf):
    import torch

    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float32,
        device=x.device,
    )
    codes = torch.stack((x & 15, x >> 4), dim=-1).flatten(-2)
    return lut[codes.long()] * torch.exp2(sf.float() - 127).repeat_interleave(32, dim=-1)


def _select_reference(scores):
    import torch

    ids = torch.arange(scores.numel(), dtype=torch.int32, device=scores.device)
    if ids.numel() <= 128:
        return ids
    # Reserving both mandatory places also handles scores that round to infinity.
    ranked = torch.argsort(scores[1:-1], descending=True, stable=True)[:126]
    return torch.cat((ids[:1], ids[1:-1][ranked], ids[-1:])).sort().values


def check(data, requests=None, *, row_indices=None):
    import torch

    q, qs, cache, table, ends, out = data
    batch, rows = ends.shape
    if requests is None:
        requests = sorted({0, batch // 2, batch - 1})
    recalled = total = 0
    for b in requests:
        lengths = ends[b].tolist()
        pages = cache[table[b, : (max(lengths) // 4 + 63) // 64].long()]
        keys = dequant(pages[:, :4096].reshape(-1, 64), pages[:, 4096:].reshape(-1, 4))
        for r in range(rows) if row_indices is None else row_indices:
            end = lengths[r]
            n = (end + 15) // 16
            count = end // 4
            score = torch.full((4 * n,), -torch.inf, device=q.device)
            if count:
                score[:count] = (dequant(q[b, r], qs[b, r]) @ keys[:count].T).amax(0)
            score = score.view(n, 4).amax(1) * (1 / math.sqrt(128))

            expected = _select_reference(score.half())
            actual = out[b, r, : len(expected)]
            if not torch.equal(expected, actual) or not (out[b, r, len(expected) :] == -1).all():
                raise ValueError(
                    f"top-k differs for request {b}, row {r}, context {end}: "
                    f"{actual.tolist()} vs {expected.tolist()}"
                )
            recalled += torch.isin(actual, _select_reference(score)).sum().item()
            total += len(expected)
    return recalled / total


def _profile(
    mode,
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
    from .block_indexer_native import PreparedIndexer

    if (num_heads, head_dim, compress_ratio, block_size, page_size, top_k) != (
        16,
        128,
        4,
        16,
        64,
        128,
    ):
        raise ValueError("unsupported indexer geometry")
    if DType.from_value(dtype) != DType.MXFP4_E2M1 or (mode != "prefill" and not 1 <= next_n <= 9):
        raise ValueError("requires MXFP4 operands and one through nine rows per request")
    if batch_size < 1 or not 1 <= context_len <= 1 << 20:
        raise ValueError("expected a positive batch and at most 1M original context tokens")
    data = operands(batch_size, context_len, next_n)
    q, qs, cache, table, ends, out = data
    if mode in ("persistent", "prefill"):
        from .block_indexer_stream import PreparedStreamIndexer

        run = PreparedStreamIndexer(q, qs, cache, table, ends, out, context_len)
    else:
        run = PreparedIndexer(q, qs, cache, table, ends, out, context_len, mode=mode)
    run()
    sample = sorted({0, 1, 7, 8, next_n // 3, next_n // 2, next_n - 1}) if next_n > 9 else None
    check(data, row_indices=sample)
    time_ms = Timer.cupti(run, clear_l2_bytes=256 << 20, warmup=2)
    if context_len <= block_size * top_k:
        bytes_read = batch_size * next_n * 4
        flops = 0
    else:
        bytes_read = batch_size * (((context_len // 4 + 63) // 64) * (4352 + 4) + next_n * 16 * 68)
        valid_keys = sum(max(1, context_len - r) // compress_ratio for r in range(next_n))
        flops = 2 * batch_size * num_heads * head_dim * valid_keys
    bytes_accessed = bytes_read + batch_size * next_n * 128 * 4
    return ComputeMetrics(
        time_ms=time_ms,
        energy_j=Energy.perf(run, per_iter_time_ms=time_ms),
        tflops=flops / (time_ms * 1e9),
        memory_bandwidth_gbps=bytes_accessed / (time_ms * 1e6),
    )


def profile_split_context(**kwargs):
    return _profile("split", **kwargs)


def profile_cooperative_grid(**kwargs):
    return _profile("cooperative", **kwargs)


def profile_persistent_tiles(**kwargs):
    return _profile("persistent", **kwargs)


def profile_persistent_prefill(num_queries, context_len, **kwargs):
    if not 1 <= num_queries <= context_len:
        raise ValueError("prefill queries must be a causal tail of the context")
    return _profile("prefill", batch_size=1, next_n=num_queries, context_len=context_len, **kwargs)
