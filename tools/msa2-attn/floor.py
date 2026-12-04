"""Read the same selected pages, Q bytes and write BF16 output, but no attention.

One CTA per selected block, with a small checksum store to prevent dead loads.
This is a gather microbenchmark (not a guaranteed lower bound).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(
    Q,
    KV,
    B,
    TAB,
    REQ,
    POS,
    OUT,
    SINK,
    C,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
):
    row, i = tl.program_id(0), tl.program_id(1)
    if i < K:
        b = tl.load(B + row * K + i)
        req = tl.load(REQ + row)
        phys = tl.load(TAB + req * C + tl.maximum(b, 0))
        x = tl.arange(0, N)
        val = tl.load(
            KV + phys * P * D + x,
            mask=(b >= 0) & (x < P * D) & (b * P + x // D <= tl.load(POS + row)),
            other=0,
        )
        tl.store(SINK + row * K + i, tl.xor_sum(val.to(tl.uint32), 0))
    if i < H:
        x = tl.arange(0, triton.next_power_of_2(D))
        q = tl.load(Q + (row * H + i) * D + x, mask=x < D, other=0)
        check = tl.xor_sum(q.to(tl.uint32), 0)
        tl.store(OUT + (row * H + i) * V + x, check.to(tl.float32), mask=x < V)


def make_floor(args, page):
    q, kv, blocks, table, req, pos, out = args
    rows, h, d = q.shape
    width = blocks.shape[-1]
    checks = torch.empty((rows, width), device=q.device, dtype=torch.int32)
    return lambda: _gather[(rows, max(h, width))](
        q.view(torch.uint8),
        kv.view(torch.uint8),
        blocks,
        table,
        req,
        pos,
        out,
        checks,
        table.shape[-1],
        h,
        d,
        out.shape[-1],
        page,
        width,
        triton.next_power_of_2(page * d),
    )
