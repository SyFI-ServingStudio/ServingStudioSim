"""Experimental streamed score fragments with fixed-reference FP8 and explicit replay."""

import torch
import triton
import triton.language as tl
import triton.profiler.language as pl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    NVMMASharedLayout,
    SliceLayout,
    SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from profiling.runners.attention.sparse_shared_kv_layout import get_tmem_reg_layout
from profiling.runners.attention.sparse_shared_kv_ping import _mma_n, _prob
from profiling.runners.attention.sparse_shared_kv_pipeline import _load
from profiling.runners.attention.sparse_shared_kv_triton import _attention


@gluon.jit
def _fast_sm(
    side: gl.constexpr,
    blocks,
    posptr,
    ps,
    ss,
    sums,
    bads,
    counts,
    score_ready,
    p_ready,
    summary,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    FR: gl.constexpr,
    EMU: gl.constexpr,
):
    row = gl.program_id(0)
    pos = gl.load(posptr + row)
    rs: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (H, FR), TensorMemoryLayout((H, FR), 1), num_warps=4
    )
    rp: gl.constexpr = get_tmem_reg_layout(
        gl.float8e4nv, (H, FR), TensorMemoryLayout((H, FR), 1), num_warps=4
    )
    hl: gl.constexpr = SliceLayout(1, rs)
    den = gl.full((H,), 0, gl.float32, layout=gl.constexpr(hl))
    bad = gl.full((H,), 0, gl.int32, layout=gl.constexpr(hl))
    count = 0
    for jt in range((triton.cdiv(K * P, B) + 1 - side) // 2):
        i = jt * 2 + side
        mbarrier.wait(score_ready.index(side), jt & 1)
        pl.enter_scope("softmax: fixed reference P fragments")
        for t in gl.static_range(B // FR):
            j = i * B + t * FR + gl.arange(0, FR, layout=gl.constexpr(SliceLayout(0, rs)))
            b = gl.load(blocks + row * K + j // P, j < K * P, other=-1)
            valid = (b >= 0) & (b * P + j % P <= pos)
            x = ss.index(side).slice(t * FR, FR).load(rs) * (1.4426950408889634 / 16.0)
            # Force replay for a score outside the upper safe band; never feed
            # a non-finite temporary to an MMA, even in a row that will replay.
            val = gl.where(valid[None, :], x, -float("inf"))
            den_ex = _prob(gl.minimum(val, 8.0), EMU)
            pp = gl.where(valid[None, :], den_ex, 0.0)
            ps.index(side).slice(t * FR, FR).store(gl.convert_layout(pp.to(gl.float8e4nv), rp))
            den += gl.sum(pp, 1)
            bad |= gl.max((val > 8.0).to(gl.int32), 1)
            count += gl.sum(valid.to(gl.int32), 0)
        mbarrier.arrive(p_ready.index(side), count=1)
        pl.exit_scope("softmax: fixed reference P fragments")
    sums.index(side).store(den)
    bads.index(side).store(bad.to(gl.float32))
    counts.index(side).store(gl.full((H,), 1.0, gl.float32, layout=gl.constexpr(hl)) * count)
    mbarrier.arrive(summary.index(side), count=1)


@gluon.jit
def _fast_epi(
    out,
    flag,
    sums,
    bads,
    counts,
    oa,
    ob,
    summary,
    out_done,
    H: gl.constexpr,
    HT: gl.constexpr,
    n: gl.constexpr,
    FR: gl.constexpr,
):
    row = gl.program_id(0)
    hg = gl.program_id(1)
    g: gl.constexpr = BlockedLayout([1, 4], [8, 4], [4, 1], [1, 0])
    hl: gl.constexpr = BlockedLayout([1], [32], [4], [0])
    mbarrier.wait(summary.index(0), 0)
    mbarrier.wait(summary.index(1), 0)
    den = sums.index(0).load(hl) + sums.index(1).load(hl)
    bad = (bads.index(0).load(hl) + bads.index(1).load(hl)) > 0
    count = counts.index(0).load(hl) + counts.index(1).load(hl)
    # If unnormalized weights average less than 1/2 then E4M3 subnormal
    # rounding may matter: redo that row using stable FP32 online maxima.
    replay = gl.max((bad | (den < count * 0.5)).to(gl.int32), 0)
    gl.store(flag + row * (HT // H) + hg, replay)
    mbarrier.wait(out_done.index((n - 1) % 2), ((n - 1) // 2) & 1)
    pl.enter_scope("epilogue: FP32 normalization and BF16 store")
    rf: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (H, FR), TensorMemoryLayout((H, FR), 1), num_warps=4
    )
    inv = gl.convert_layout(1.0 / gl.maximum(den, 1e-30), gl.constexpr(SliceLayout(1, rf)))
    h = hg * H + gl.arange(0, H, layout=gl.constexpr(SliceLayout(1, g)))
    d = gl.arange(0, FR, layout=gl.constexpr(SliceLayout(0, g)))
    for t in gl.static_range(192 // FR):
        if t * FR < 64:
            acc = oa.slice(t * FR, FR).load(rf)
        else:
            acc = ob.slice(t * FR - 64, FR).load(rf)
        gl.store(
            out + (row * HT + h[:, None]) * 192 + t * FR + d[None, :],
            gl.convert_layout(acc * inv[:, None], g),
        )
    pl.exit_scope("epilogue: FP32 normalization and BF16 store")


@gluon.jit
def _fast(
    Q,
    DESC,
    BLOCK,
    TAB,
    REQ,
    POS,
    OUT,
    FLAG,
    C,
    HT: gl.constexpr,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    ST: gl.constexpr,
    EMU: gl.constexpr,
    FR: gl.constexpr,
):
    row = gl.program_id(0)
    hg = gl.program_id(1)
    kl: gl.constexpr = NVMMASharedLayout(64, 8)
    g: gl.constexpr = BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    h = hg * H + gl.arange(0, H, layout=gl.constexpr(SliceLayout(1, g)))
    d = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, g)))
    q = gl.allocate_shared_memory(gl.float8e4nv, [H, 256], kl)
    q.store(gl.load(Q + (row * HT + h[:, None]) * 256 + d[None, :]))
    fence_async_shared()
    k = gl.allocate_shared_memory(gl.float8e4nv, [ST, B, 256], kl)
    p = allocate_tensor_memory(gl.float8e4nv, [2, H, B], TensorMemoryLayout((H, B), 1))
    ss = allocate_tensor_memory(gl.float32, [2, H, B], TensorMemoryLayout((H, B), 1))
    oa = allocate_tensor_memory(gl.float32, [H, 64], TensorMemoryLayout((H, 64), 1))
    ob = allocate_tensor_memory(gl.float32, [H, 128], TensorMemoryLayout((H, 128), 1))
    stats_layout: gl.constexpr = SwizzledSharedLayout(1, 1, 1, [0])
    mx = gl.allocate_shared_memory(gl.float32, [2, H], stats_layout)
    alpha = gl.allocate_shared_memory(gl.float32, [2, H], stats_layout)
    z = gl.allocate_shared_memory(gl.float32, [2, H], stats_layout)
    bar: gl.constexpr = mbarrier.MBarrierLayout()
    free = gl.allocate_shared_memory(gl.int64, [ST, 1], bar)
    ready = gl.allocate_shared_memory(gl.int64, [ST, 1], bar)
    sr = gl.allocate_shared_memory(gl.int64, [2, 1], bar)
    pr = gl.allocate_shared_memory(gl.int64, [2, 1], bar)
    od = gl.allocate_shared_memory(gl.int64, [2, 1], bar)
    mr = gl.allocate_shared_memory(gl.int64, [2, 1], bar)
    zr = gl.allocate_shared_memory(gl.int64, [2, 1], bar)
    for i in gl.static_range(ST):
        mbarrier.init(free.index(i), count=1)
        mbarrier.init(ready.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(sr.index(i), count=1)
        mbarrier.init(pr.index(i), count=1)
        mbarrier.init(od.index(i), count=1)
        mbarrier.init(mr.index(i), count=1)
        mbarrier.init(zr.index(i), count=1)
    n: gl.constexpr = triton.cdiv(K * P, B)
    gl.warp_specialize(
        [
            (_fast_epi, (OUT, FLAG, mx, alpha, z, oa, ob, zr, od, H, HT, n, FR)),
            (_fast_sm, (0, BLOCK, POS, p, ss, mx, alpha, z, sr, pr, zr, H, K, P, B, FR, EMU)),
            (_fast_sm, (1, BLOCK, POS, p, ss, mx, alpha, z, sr, pr, zr, H, K, P, B, FR, EMU)),
            (_load, (DESC, BLOCK, TAB, REQ, POS, C, K, P, B, ST, k, ready, free, True)),
            (_mma_n, (q, k, p, ss, oa, ob, ready, free, sr, pr, od, n, ST)),
        ],
        [4, 4, 1, 1],
        [152, 152, 32, 32],
    )
    for i in gl.static_range(ST):
        mbarrier.invalidate(free.index(i))
        mbarrier.invalidate(ready.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(sr.index(i))
        mbarrier.invalidate(pr.index(i))
        mbarrier.invalidate(od.index(i))
        mbarrier.invalidate(mr.index(i))
        mbarrier.invalidate(zr.index(i))


@triton.jit
def _replay(
    q,
    kv,
    b,
    t,
    req,
    pos,
    out,
    flags,
    c,
    r,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
):
    row, hg = tl.program_id(0), tl.program_id(1)
    if tl.load(flags + row * (H // BH) + hg * 32 // BH) != 0:
        _attention(q, kv, b, t, req, pos, out, out, out, c, r, H, D, V, P, K, 1, 32, 64, D)


def make_launch(args, page, *, fragment=32, headtile=128, emu=False):
    q, kv, blocks, table, req, pos, out = args
    rows, ht, d = q.shape
    h = min(headtile, ht)
    desc = TensorDescriptor.from_tensor(kv, [page, 64], NVMMASharedLayout(64, 8))
    flags = torch.empty((rows, ht // h), device=q.device, dtype=torch.int32)

    def launch():
        _fast[(rows, ht // h)](
            q,
            desc,
            blocks,
            table,
            req,
            pos,
            out,
            flags,
            table.shape[1],
            ht,
            h,
            blocks.shape[1],
            page,
            128,
            3,
            emu,
            fragment,
            num_warps=4,
            maxnreg=120,
        )
        _replay[(rows, ht // 32, 1)](
            q,
            kv,
            blocks,
            table,
            req,
            pos,
            out,
            flags,
            table.shape[1],
            rows,
            ht,
            d,
            out.shape[-1],
            page,
            blocks.shape[1],
            h,
            num_warps=4,
            num_stages=2,
        )
        return out

    launch.flags = flags
    return launch
