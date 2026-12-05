"""Vectorized, exact page-layout floor. LDG variants match membound-floor's 16 B loads.

Unlike a flat copy this remaps logical selected pages and honors each query's causal
end. Read KV and Q, write exactly BF16 output bytes and one checksum word/reader CTA.
Checksums ensure vector loads from *all* components contribute. No attention math.
"""

import argparse

import numpy as np
import torch
import triton
import triton.language as tl
from cold_time import cold_us

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs


@triton.jit
def _gather16(
    Q,
    KV,
    BLOCK,
    TABLE,
    REQ,
    POS,
    OUT,
    CHECK,
    C,
    H: tl.constexpr,
    K: tl.constexpr,
    NU: tl.constexpr,
    L2: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    kv_units: tl.constexpr = K * 16 * 256 // 16
    q_units: tl.constexpr = H * 256 // 16
    o_units: tl.constexpr = H * 192 * 2 // 16
    kv_ctas: tl.constexpr = triton.cdiv(kv_units, NU)
    q_ctas: tl.constexpr = triton.cdiv(q_units, NU)
    x = tl.arange(0, NU)
    if tile < kv_ctas + q_ctas:
        if tile < kv_ctas:
            u = tile * NU + x
            group = u // 256
            token = (u // 16) % 16
            block = tl.load(BLOCK + row * K + group, group < K, other=-1)
            valid = (block >= 0) & (block * 16 + token <= tl.load(POS + row))
            phys = tl.load(TABLE + tl.load(REQ + row) * C + block, valid, other=0)
            addr = KV + phys.to(tl.int64) * 4096 + (u % 256) * 16
        else:
            u = (tile - kv_ctas) * NU + x
            valid = u < q_units
            addr = Q + (row * q_units + u) * 16
        instr: tl.constexpr = (
            "ld.global.nc.L1::no_allocate.L2::256B.v4.u32" if L2 else "ld.global.v4.u32"
        )
        v = tl.inline_asm_elementwise(
            "{.reg .pred p; .reg .b32 a,b,c,d; setp.ne.u32 p,$2,0; "
            "mov.b32 a,0; mov.b32 b,0; mov.b32 c,0; mov.b32 d,0; @p "
            + instr
            + " {a,b,c,d},[$1]; xor.b32 a,a,b; xor.b32 c,c,d; xor.b32 $0,a,c;}",
            constraints="=r,l,r",
            args=[addr, valid.to(tl.int32)],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )
        tl.store(CHECK + row * (kv_ctas + q_ctas) + tile, tl.xor_sum(v, 0))
    else:
        u = (tile - kv_ctas - q_ctas) * NU + x
        addr = OUT + (row * o_units + u) * 16
        tl.inline_asm_elementwise(
            "{.reg .pred p;setp.ne.u32 p,$2,0; "
            "@p st.global.cs.v4.u32 [$1], {0,0,0,0}; mov.b32 $0,0;}",
            constraints="=r,l,r",
            args=[addr, (u < o_units).to(tl.int32)],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


def run(rows, context, h, units, warps, l2, check, args=None):
    if args is None:
        args = make_inputs(rows, context, h, 256, 192, 16, 128, 0)
    q, kv, ids, table, req, pos, out = args
    k = ids.shape[-1]
    nk = triton.cdiv(k * 256, units)
    nq = triton.cdiv(h * 16, units)
    no = triton.cdiv(h * 24, units)
    crc = torch.empty((rows, nk + nq), device=q.device, dtype=torch.int32)

    def launch():
        _gather16[(rows, nk + nq + no)](
            q.view(torch.uint8),
            kv.view(torch.uint8),
            ids,
            table,
            req,
            pos,
            out.view(torch.uint8),
            crc,
            table.shape[1],
            h,
            k,
            units,
            l2,
            num_warps=warps,
        )

    launch()
    torch.cuda.synchronize()
    if check:
        tokens = ids[0, :, None].long() * 16 + torch.arange(16, device=q.device)
        valid = (ids[0, :, None] >= 0) & (tokens <= pos[0])
        tokens = tokens[valid]
        phy = table[req[0], tokens // 16].long() * 16 + tokens % 16
        data = kv.view(torch.uint8)[phy].cpu().numpy().view(np.uint32)
        gold = np.bitwise_xor.reduce(data.ravel(), initial=np.uint32(0))
        assert np.bitwise_xor.reduce(crc[0, :nk].cpu().numpy().view(np.uint32)) == gold
        assert np.bitwise_xor.reduce(
            crc[0, nk:].cpu().numpy().view(np.uint32)
        ) == np.bitwise_xor.reduce(q[0].view(torch.uint8).cpu().numpy().view(np.uint32).ravel())
        assert out.count_nonzero().item() == 0
    us = cold_us(launch, max_iter=48)
    return us


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--contexts", nargs="+", type=int, default=[32768, 262144, 1048576])
    a = p.parse_args()
    if a.smoke:
        print("verified", run(3, 67, 16, 512, 4, True, True), "us")
    else:
        for ctx in a.contexts:
            for h in [16, 128]:
                for n in [512, 1024, 2048, 4096]:
                    for w in [4, 8]:
                        for lk in [False, True]:
                            us = run(1024, ctx, h, n, w, lk, False)
                            print(f"GATHER,1024,{ctx},{h},{n},{w},{int(lk)},{us:.3f}", flush=True)
