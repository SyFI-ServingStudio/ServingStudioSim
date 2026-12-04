"""Block-table FP8 MQA with independent page splits for otherwise idle SMs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attention(
    Q,
    KV,
    BLOCK,
    TABLE,
    REQ,
    POS,
    OUT,
    PART,
    LSE,
    COLUMNS,
    ROWS,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    PAGE: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    row, hg, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    hh = hg * BH + tl.arange(0, BH)
    dd = tl.arange(0, BD)
    q = tl.load(
        Q + (row * H + hh[:, None]) * D + dd[None, :],
        mask=(hh[:, None] < H) & (dd[None, :] < D),
        other=0.0,
    )
    req = tl.load(REQ + row)
    pos = tl.load(POS + row)
    m = tl.full((BH,), -1e30, tl.float32)
    denom = tl.full((BH,), 0, tl.float32)
    acc = tl.full((BH, BD), 0, tl.float32)
    for chunk in range(triton.cdiv(triton.cdiv(K * PAGE, BN), S)):
        j = (chunk * S + split) * BN + tl.arange(0, BN)
        block = tl.load(BLOCK + row * K + j // PAGE, j < K * PAGE, other=-1)
        valid = (block >= 0) & (block * PAGE + j % PAGE <= pos)
        phys = tl.load(TABLE + req * COLUMNS + block, valid, other=0)
        token = phys * PAGE + j % PAGE
        k = tl.load(
            KV + token[:, None].to(tl.int64) * D + dd[None, :],
            valid[:, None] & (dd[None, :] < D),
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / tl.sqrt(float(D)))
        scores = tl.where(valid[None, :], scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 1))
        p = tl.exp2(scores - new_m[:, None])
        alpha = tl.exp2(m - new_m)
        denom = denom * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.float8e4nv), k, acc * alpha[:, None])
        m = new_m
    acc /= tl.maximum(denom, 1e-30)[:, None]
    out_idx = (row * H + hh[:, None]) * V + dd[None, :] - (D - V)
    mask = (hh[:, None] < H) & (dd[None, :] >= D - V) & (dd[None, :] < D)
    if S == 1:
        tl.store(OUT + out_idx, acc, mask)
    else:
        tl.store(PART + split * ROWS * H * V + out_idx, acc, mask)
        tl.store(
            LSE + (split * ROWS + row) * H + hh,
            tl.where(denom > 0, m + tl.log2(denom), -1e30),
            hh < H,
        )


@triton.jit
def _merge(
    PART, LSE, OUT, ROWS, H: tl.constexpr, V: tl.constexpr, S: tl.constexpr, BV: tl.constexpr
):
    rh, dv = tl.program_id(0), tl.program_id(1) * BV + tl.arange(0, BV)
    splits = tl.arange(0, S)
    lse = tl.load(LSE + splits * ROWS * H + rh)
    weight = tl.exp2(lse - tl.max(lse, 0))
    val = tl.load(
        PART + (splits[:, None] * ROWS * H + rh) * V + dv[None, :], dv[None, :] < V, other=0
    )
    tl.store(OUT + rh * V + dv, tl.sum(weight[:, None] * val, 0) / tl.sum(weight, 0), dv < V)


def make_launch(args, page, *, override_splits=None, override_bn=None, override_bh=None):
    q, kv, blocks, table, req, pos, out = args
    rows, h, d = q.shape
    v, width = out.shape[-1], blocks.shape[-1]
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    bh = override_bh or min(triton.next_power_of_2(h), 32)
    bn = override_bn or 64
    bh = max(bh, 16)
    groups = triton.cdiv(h, bh)
    ntiles = triton.cdiv(width * page, bn)
    # Spread each row across otherwise idle SMs. S is a power of two for the merge.
    splits = override_splits or min(
        triton.next_power_of_2(ntiles), triton.next_power_of_2(triton.cdiv(sms, rows * groups))
    )
    if splits > 1:
        part = torch.empty((splits, rows, h, v), dtype=torch.float32, device=q.device)
        lse = torch.empty((splits, rows, h), dtype=torch.float32, device=q.device)
    else:
        part = lse = out  # unused pointers; no allocations on the no-merge path

    def launch():
        _attention[(rows, groups, splits)](
            q,
            kv,
            blocks,
            table,
            req,
            pos,
            out,
            part,
            lse,
            table.shape[-1],
            rows,
            h,
            d,
            v,
            page,
            width,
            splits,
            bh,
            bn,
            triton.next_power_of_2(d),
            num_warps=4,
            num_stages=2,
        )
        if splits > 1:
            _merge[(rows * h, triton.cdiv(v, 32))](
                part, lse, out, rows, h, v, splits, 32, num_warps=4
            )
        return out

    return launch
