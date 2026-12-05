"""Score a causal 8192-row chunk of a single long request with the fused MMA epilogue."""

import torch
import triton
import triton.language as tl

from profiling.profilers.timer import Timer
from profiling.runners.attention.fused_block_indexer_decode import dequant, operands


@triton.jit
def _score(
    Q,
    QS,
    Cache,
    Table,
    Ends,
    Scores,
    n_pages,
    stride,
    ROWS: tl.constexpr,
    KEY_TILE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    req = tl.program_id(1)
    key = tile * KEY_TILE + tl.arange(0, KEY_TILE)
    byte = tl.arange(0, 64)
    sf = tl.arange(0, 4)
    head = tl.arange(0, HEAD_TILE)
    # Pages have separate value and scale planes, with four E8M0 scales per key.
    pg = tl.load(Table + req * n_pages + key // 64, key // 64 < n_pages, 0)
    base = pg.to(tl.int64) * (64 * 68)
    k = tl.load(Cache + (base + key % 64 * 64)[:, None] + byte[None, :])
    ks = tl.load(Cache + (base + 4096 + key % 64 * 4)[:, None] + sf[None, :])
    idx = req * (ROWS * 16) + head
    q = tl.load(Q + idx[:, None] * 64 + byte[None, :], head[:, None] < ROWS * 16, 0)
    qs = tl.load(QS + idx[:, None] * 4 + sf[None, :], head[:, None] < ROWS * 16, 127)
    dots = tl.dot_scaled(k, ks, "e2m1", tl.trans(q), qs, "e2m1")
    keys_by_row = tl.max(tl.reshape(dots, (KEY_TILE, HEAD_TILE // 16, 16)), 2)
    row = tl.arange(0, HEAD_TILE // 16)
    end = tl.load(Ends + req * ROWS + row, row < ROWS, 0)
    valid = key[:, None] < end[None, :] // 4
    scores = tl.max(
        tl.reshape(
            tl.where(valid, keys_by_row, -float("inf")), (KEY_TILE // 4, 4, HEAD_TILE // 16)
        ),
        1,
    )
    block = tile * (KEY_TILE // 4) + tl.arange(0, KEY_TILE // 4)
    local = (end - 1) // 16
    # Monotone uint16 encoding, with 65535 reserved for forced blocks and 0
    # for padding. Reserve a different code even if a finite score rounds to inf.
    bits = (scores * 0.08838834764831845).to(tl.float16).to(tl.uint16, bitcast=True)
    bits = tl.where(bits == 0x8000, 0, bits).to(tl.uint16)
    rank = bits ^ tl.where(bits >= 0x8000, 0xFFFF, 0x8000).to(tl.uint16)
    rank = tl.where((block[:, None] == 0) | (block[:, None] == local[None, :]), 65535, rank)
    rank = tl.where(block[:, None] <= local[None, :], rank, 0)
    tl.store(
        Scores + (req * ROWS + row[None, :]).to(tl.int64) * stride + block[:, None],
        rank,
        (row[None, :] < ROWS) & (block[:, None] < stride),
    )


def main():
    for ctx in [94000, 166000]:
        _, _, cache, table0, _, _ = operands(1, ctx, 1)
        stride = (ctx + 15) // 16
        rows = 8192
        g = torch.Generator(device="cuda").manual_seed(431)
        q = torch.randint(0, 256, (rows, 16, 64), device="cuda", dtype=torch.uint8, generator=g)
        sf = torch.randint(125, 129, (rows, 16, 4), device="cuda", dtype=torch.uint8, generator=g)
        ends = torch.arange(ctx - rows + 1, ctx + 1, device="cuda", dtype=torch.int32)
        out = torch.empty((rows, stride), device="cuda", dtype=torch.uint16)
        pages = cache[table0[0].long()]
        keys = dequant(pages[:, :4096].reshape(-1, 64), pages[:, 4096:].reshape(-1, 4))
        for tile_rows in (4, 8, 16):
            table = table0.expand(rows // tile_rows, -1).contiguous()

            def run():
                _score[(triton.cdiv(stride, 32), rows // tile_rows)](
                    q,
                    sf,
                    cache,
                    table,
                    ends,
                    out,
                    table.shape[1],
                    stride,
                    tile_rows,
                    128,
                    tile_rows * 16,
                    num_warps=4,
                )

            run()
            for r in [0, 1, 17, rows // 2, rows - 1]:
                n = ends[r].item()
                tmp = torch.full((stride * 4,), -torch.inf, device="cuda")
                tmp[: n // 4] = (dequant(q[r], sf[r]) @ keys[: n // 4].T).amax(0)
                scores = tmp.reshape(-1, 4).amax(1).mul(128**-0.5).half()
                bits = scores.view(torch.int16).int() & 65535
                bits = torch.where(bits == 32768, 0, bits)
                bits ^= torch.where(bits >= 32768, 65535, 32768)
                local = (n - 1) // 16
                bits[0] = bits[local] = 65535
                bits[local + 1 :] = 0
                assert torch.equal(bits, out[r].int())
            print(
                ctx, tile_rows, 1000 * Timer.cupti(run, rep=9, clear_l2_bytes=256 << 20), flush=True
            )


if __name__ == "__main__":
    main()
