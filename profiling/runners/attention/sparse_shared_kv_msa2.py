"""MiniMax's official MSA v2 Q8KV8 sparse attention on the shared-vector inputs.

The official wrapper (github.com/MiniMax-AI/MSA ``nv_dev``,
``inference.msa_v2.attention.BatchAttentionWithPagedKVCacheWrapper``) takes the
same operation as this kind -- unscaled E4M3 Q and E4M3 cache vector, 128 heads,
QK 256 / V = the last 192 dimensions, 16-token logical blocks, top-128, BF16
output, softmax scale 1/16 -- in its own paging contract:

- the cache is paged in 128-token pages (``[pages, 128, 256]``), so the
  synthetic 16-token pages of ``make_inputs`` are regrouped, eight logical
  pages to one 128-token page, and the 128-token pages are placed in a random
  physical order. Every token keeps its logical position and its bytes, so the
  FP32 oracle of the other backends checks this output unchanged;
- one request is a run of successive rows (``make_inputs`` groups); its KV
  length is its last row's position plus one, and its rows are the last ones;
- ``topk_indices`` is ``[1, rows, 128]`` logical block IDs, ``topk_length`` the
  live count, and the row's own (local) block must be the last live entry, so
  it is swapped there from wherever ``make_inputs`` drew it.

``plan()`` (per step in serving, shared by all layers) is outside the timed
call; every kernel ``run()`` launches is timed. ``plan()`` also chooses the
kernel family from the query layout and device (``_dispatch.select_family``):
on SM100 at most 128 rows, or verify-sized requests up to the decode family's
row limit, run the decode kernel, and a longer prefill chunk the paged
prefill kernel; SM103 has its own criteria. A prefill row key
(``rows_per_request`` 0) therefore times the prefill kernel the runtime
launches for that chunk.
"""

from __future__ import annotations

import math

TOPK_CAPACITY = 128
PAGE_TOKENS = 128


def official_inputs(args, block):
    """Translate ``make_inputs`` operands to the official paged-logical contract.

    Returns ``(cu_seqlens_q [requests + 1] CPU, seq_lens, page_table, kv,
    topk_indices, topk_length, max_kv_len)``.
    """
    import torch

    q, cache, blocks, table, req, pos, out = args
    device = q.device
    rows, width = blocks.shape
    if width > TOPK_CAPACITY:
        raise ValueError(f"the official wrapper selects at most {TOPK_CAPACITY} blocks")
    per_page = PAGE_TOKENS // block
    tables, pages16 = table.shape
    pages128 = math.ceil(pages16 / per_page)

    # A request starts wherever a row's position does not follow the last one.
    pos_cpu = pos.cpu()
    starts = [0] + [i for i in range(1, rows) if pos_cpu[i] <= pos_cpu[i - 1]]
    bounds = starts + [rows]
    cu_q = torch.tensor(bounds, dtype=torch.int32)
    last = torch.tensor([bounds[k + 1] - 1 for k in range(len(starts))], dtype=torch.long)
    seq_lens = (pos_cpu[last].long() + 1).to(torch.int32).to(device)
    request_table = req[torch.tensor(starts, dtype=torch.long, device=device)].long()

    # 128-token page j of a table holds its 16-token pages per_page*j ... per_page*j + 7;
    # the tail past the context stays zero. Physical 128-token pages are permuted.
    gen = torch.Generator(device="cpu").manual_seed(2311)
    physical = torch.randperm(tables * pages128, generator=gen).to(torch.int32)
    page_table = physical.view(tables, pages128).to(device)
    logical = torch.arange(pages16, device=device)
    slot = page_table[:, logical // per_page].long() * per_page + logical % per_page
    kv = torch.zeros((tables * pages128, PAGE_TOKENS, cache.shape[-1]), dtype=torch.uint8, device=device)
    pages = cache.view(torch.uint8).view(-1, block, cache.shape[-1])
    kv.view(-1, block, cache.shape[-1]).index_copy_(0, slot.flatten(), pages[table.flatten().long()])

    # Live entries are a prefix of each row; move the local block to the last live slot.
    count = (blocks >= 0).sum(1)
    local = pos.long() // block
    at = (blocks.long() == local[:, None]).int().argmax(1)
    topk = torch.full((rows, TOPK_CAPACITY), -1, dtype=torch.int32, device=device)
    topk[:, :width] = blocks
    end = (count - 1).clamp_min(0)
    moved = topk.gather(1, end[:, None])
    topk.scatter_(1, at[:, None], moved)
    topk.scatter_(1, end[:, None], local[:, None].to(torch.int32))
    return (
        cu_q,
        seq_lens,
        page_table[request_table].contiguous(),
        kv.view(torch.float8_e4m3fn),
        topk[None].contiguous(),
        count.to(torch.int32)[None].contiguous(),
        int(pos_cpu.max()) + 1,
    )


def make_launch(args, block):
    import torch
    from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper

    q, out = args[0], args[-1]
    cu_q, seq_lens, page_table, kv, topk, topk_length, max_kv_len = official_inputs(args, block)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(cu_q, seq_lens, page_table, kv_dtype=torch.float8_e4m3fn, max_kv_len=max_kv_len)

    def launch():
        wrapper.run(q, kv, topk, topk_length, out=out)

    return launch
