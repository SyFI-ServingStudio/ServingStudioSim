"""Synthetic paged MQA inputs and an independent FP32 attention reference."""

import math

import numpy as np
import torch

from profiling.runners.attention.distinct_rows import distinct_block_tokens


def select_blocks(rows, context, qk_dim, page, topk, rows_per_request):
    """Numpy ``(blocks, table, request, position)`` of :func:`make_inputs`, from a fixed seed."""
    width = min(topk, math.ceil(context / page))
    group = min(rows, context, rows_per_request or rows)
    pages = math.ceil(context / page)
    requests = math.ceil(rows / group)
    tables = max(1, min(requests, (1 << 30) // (pages * page * qk_dim)))
    rng = np.random.default_rng(1905)
    table = rng.permutation(pages * tables).astype(np.int32).reshape(tables, pages)
    req = np.arange(rows, dtype=np.int32) // group % tables
    pos = context - group + np.arange(rows, dtype=np.int32) % group
    blocks = np.full((rows, width), -1, dtype=np.int32)
    for i, p in enumerate(pos):
        last = int(p) // page
        if last < width:
            blocks[i, : last + 1] = np.arange(last + 1)
        else:
            # First and last two local pages are always selected if space permits.
            fixed = [last, 0, last - 1][:width]
            rest = rng.choice(last - 2, width - len(fixed), replace=False) + 1 if width > 3 else []
            blocks[i] = rng.permutation(np.asarray([*fixed, *rest], dtype=np.int32))
    return blocks, table, req, pos


def tokens_read(blocks, table, req, pos, page):
    """``(pairs, distinct)`` visible tokens of the selected blocks: summed over
    the rows, and each physical cache token once."""
    visible = (pos[:, None] - blocks * page + 1).clamp(0, page) * (blocks >= 0)
    physical = torch.where(blocks >= 0, table[req.long()].gather(1, blocks.clamp(min=0).long()), -1)
    return int(visible.sum()), distinct_block_tokens(torch, physical, visible)


def make_inputs(
    rows, context, heads, qk_dim, v_dim, page, topk, rows_per_request, *, device="cuda"
):
    """context is the final visible length in a group of successive query rows.

    Each request's page table is randomly permuted. Bound the synthetic cache,
    not the queried geometry: if the nominal cache exceeds 1 GiB, cycle request
    tables. Random choices per row are still independent. Never store an R×C
    tensor of scores or a full projection tensor for the KV input.
    """
    selection = select_blocks(rows, context, qk_dim, page, topk, rows_per_request)
    generator = torch.Generator(device=device).manual_seed(1719)
    # Bounded, signed E4M3 bytes; initialize directly without a large FP32 cache.
    cache = (
        torch.randint(
            0,
            256,
            (selection[1].size * page, qk_dim),
            dtype=torch.uint8,
            generator=generator,
            device=device,
        )
        .bitwise_and_(0xBF)
        .view(torch.float8_e4m3fn)
    )
    q = torch.randn(
        (rows, heads, qk_dim), generator=generator, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    meta = [torch.as_tensor(a, device=device) for a in selection]
    out = torch.empty((rows, heads, v_dim), dtype=torch.bfloat16, device=device)
    return q, cache, *meta, out


def reference(args, page, row, *, ordered_dot=False, center_keys=False):
    q, kv, blocks, tables, req, pos, out = args
    ids = blocks[row].long()
    ids = ids[ids >= 0]
    tokens = ids[:, None] * page + torch.arange(page, device=q.device)
    tokens = tokens[tokens <= pos[row]]
    if tokens.numel() == 0:
        return torch.zeros_like(out[row])
    physical = tables[req[row].long(), tokens // page].long() * page + tokens % page
    # Index bytes (also works on CPU backends without FP8 advanced indexing).
    k = kv.view(torch.uint8)[physical].view(kv.dtype).float()
    query = q[row].float()
    # Subtracting one visible key adds a common per-head logit offset.
    # This equivalent form retains the score differences of an input with a
    # dominant common component while preserving the original values below.
    score_keys = k - k[:1] if center_keys else k
    if ordered_dot:
        # cuBLAS chooses different reduction trees across CUDA releases. A
        # large common score can turn their rounding differences into different
        # probabilities. Define a reproducible FP32 oracle for such fixtures.
        scores = query.new_zeros((query.shape[0], k.shape[0]))
        for dim in range(k.shape[-1]):
            scores.addcmul_(query[:, dim, None], score_keys[None, :, dim])
    else:
        scores = query @ score_keys.T
    s = scores / math.sqrt(k.shape[-1])
    return (s.softmax(dim=-1) @ k[:, -out.shape[-1] :]).to(out.dtype)


def check_output(actual, expected):
    """E4M3 probability rounding: check *each head's* relative L2 norm error.

    FP8 PV rounds each online tile's unnormalized probabilities to E4M3
    (unit roundoff 1/16). Componentwise relative errors near cancellation
    do not measure attention accuracy. Also require exactly zero empty rows.
    """
    actual, expected = actual.float(), expected.float()
    scale = torch.linalg.vector_norm(expected, dim=-1)
    err = torch.linalg.vector_norm(actual - expected, dim=-1)
    torch.testing.assert_close(actual[scale == 0], expected[scale == 0], atol=0, rtol=0)
    if not torch.all(err <= 0.06 * scale):
        raise AssertionError(
            f"max per-head relative L2 error: {(err / scale.clamp_min(1e-30)).max().item()}"
        )
