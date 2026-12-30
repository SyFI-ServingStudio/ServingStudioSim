"""Alternate score tiles between two softmax warpgroups; correction/epilogue
owns the output accumulators. Only H-element row statistics cross groups.
Producer and MMA issuer follow the same page-TMA/UMMA schedule as pipeline.py.
"""

import triton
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
    tcgen05_mma,
)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from profiling.runners.attention.sparse_shared_kv_layout import get_tmem_reg_layout
from profiling.runners.attention.sparse_shared_kv_pipeline import _load, _mma


@gluon.constexpr_function
def _pair(a, b):
    return (int(a), int(b))


@gluon.jit
def _prob(x, EMU: gl.constexpr):
    if EMU:
        # Two independent lanes per thread: one SFU exp2 and one FP32 cubic.
        # The branch is static within the register fragment. Approximation
        # error (<1e-3 relative on [0,1]) is below E4M3 PV rounding.
        return gl.inline_asm_elementwise(
            """{
          .reg .f32 z,f,n,t; .reg .b32 expbits,fracbits;
          ex2.approx.ftz.f32 $0,$2;
          max.ftz.f32 z,$3,0fC2FE0000;
          add.rm.ftz.f32 n,z,0f4B400000;
          sub.rn.f32 f,n,0f4B400000; sub.rn.f32 f,z,f;
          fma.rn.f32 t,0f3DA1C7E1,f,0f3E63F390;
          fma.rn.f32 t,t,f,0f3F317218;
          fma.rn.f32 t,t,f,0f3F800000;
          mov.b32 expbits,n; shl.b32 expbits,expbits,23;
          mov.b32 fracbits,t; add.s32 fracbits,fracbits,expbits; mov.b32 $1,fracbits;
        }""",
            constraints="=f,=f,f,f",
            args=[x],
            dtype=gl.float32,
            is_pure=True,
            pack=2,
        )
    return gl.exp2(x)


@gluon.jit
def _sm(
    side: gl.constexpr,
    blocks,
    posptr,
    ps,
    ss,
    mx,
    alpha,
    z,
    score_ready,
    mx_ready,
    stats_ready,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    EMU: gl.constexpr,
    NAT: gl.constexpr,
    NORM: gl.constexpr,
):
    row = gl.program_id(0)
    pos = gl.load(posptr + row)
    ss_shape: gl.constexpr = _pair(H, B) if NORM else _pair(B, H)
    rs: gl.constexpr = get_tmem_reg_layout(
        gl.float32, ss_shape, TensorMemoryLayout(ss_shape, 1), num_warps=4
    )
    soft: gl.constexpr = (
        rs
        if NAT
        else (
            BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
            if NORM
            else BlockedLayout([2, 1], [8, 4], [4, 1], [0, 1])
        )
    )
    h: gl.constexpr = SliceLayout(1 if NORM else 0, soft)
    for jtile in range((triton.cdiv(K * P, B) + 1 - side) // 2):
        i = 2 * jtile + side
        j = i * B + gl.arange(0, B, layout=gl.constexpr(SliceLayout(0 if NORM else 1, soft)))
        b = gl.load(blocks + row * K + j // P, j < K * P, other=-1)
        valid = (b >= 0) & (b * P + j % P <= pos)
        pl.enter_scope("softmax: wait S")
        mbarrier.wait(score_ready.index(side), jtile & 1)
        pl.exit_scope("softmax: wait S")
        pl.enter_scope("softmax: logits and max")
        s = gl.convert_layout(ss.index(side).load(rs), soft) * (1.4426950408889634 / 16.0)
        s = gl.where(valid[None, :] if NORM else valid[:, None], s, -float("inf"))
        top = gl.max(s, 1 if NORM else 0)
        old = gl.full((H,), -1e30, gl.float32, layout=gl.constexpr(h))
        if i > 0:
            mbarrier.wait(mx_ready.index(1 - side), ((i - 1) // 2) & 1)
            old = mx.index(1 - side).load(h)
        new = gl.where(top > old + 4.0, top, old)
        pl.exit_scope("softmax: logits and max")
        pl.enter_scope("softmax: exp2 sum and P")
        mx.index(side).store(new)
        mbarrier.arrive(mx_ready.index(side), count=1)
        rel = s - (new[:, None] if NORM else new[None, :])
        p = _prob(rel, EMU)
        # Zero case explicit also for the approximation's -127 clamp.
        p = gl.where(valid[None, :] if NORM else valid[:, None], p, 0.0)
        alpha.index(side).store(gl.exp2(old - new))
        z.index(side).store(gl.sum(p, 1 if NORM else 0))
        if NORM:
            rp: gl.constexpr = get_tmem_reg_layout(
                gl.float8e4nv, (H, B), TensorMemoryLayout((H, B), 1), num_warps=4
            )
            ps.index(side).store(gl.convert_layout(p.to(gl.float8e4nv), rp))
        else:
            ps.index(side).store(p.to(gl.float8e4nv))
            fence_async_shared()
        mbarrier.arrive(stats_ready.index(side), count=1)
        pl.exit_scope("softmax: exp2 sum and P")


@gluon.jit
def _correct(
    out,
    alpha,
    z,
    oa,
    ob,
    stats_ready,
    p_ready,
    out_done,
    H: gl.constexpr,
    HT: gl.constexpr,
    n: gl.constexpr,
    NORM: gl.constexpr,
):
    row = gl.program_id(0)
    hg = gl.program_id(1)
    g: gl.constexpr = BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    hl: gl.constexpr = BlockedLayout([1], [32], [4], [0])
    ash: gl.constexpr = _pair(H, 64) if NORM else _pair(64, H)
    bsh: gl.constexpr = _pair(H, 128) if NORM else _pair(128, H)
    ra: gl.constexpr = get_tmem_reg_layout(gl.float32, ash, TensorMemoryLayout(ash, 1), num_warps=4)
    rb: gl.constexpr = get_tmem_reg_layout(gl.float32, bsh, TensorMemoryLayout(bsh, 1), num_warps=4)
    den = gl.full((H,), 0, gl.float32, layout=gl.constexpr(hl))
    for i in range(n):
        slot = i % 2
        phase = (i // 2) & 1
        pl.enter_scope("correction: wait stats")
        mbarrier.wait(stats_ready.index(slot), phase)
        pl.exit_scope("correction: wait stats")
        pl.enter_scope("correction: rescale")
        a = alpha.index(slot).load(hl)
        den = den * a + z.index(slot).load(hl)
        if i > 0 and (gl.min(a, 0) < 1.0):
            mbarrier.wait(out_done.index((i - 1) % 2), ((i - 1) // 2) & 1)
            a1 = gl.convert_layout(a, gl.constexpr(SliceLayout(1 if NORM else 0, ra)))
            a2 = gl.convert_layout(a, gl.constexpr(SliceLayout(1 if NORM else 0, rb)))
            oa.store(oa.load(ra) * (a1[:, None] if NORM else a1[None, :]))
            ob.store(ob.load(rb) * (a2[:, None] if NORM else a2[None, :]))
        mbarrier.arrive(p_ready.index(slot), count=1)
        pl.exit_scope("correction: rescale")
    mbarrier.wait(out_done.index((n - 1) % 2), ((n - 1) // 2) & 1)
    pl.enter_scope("epilogue: normalize and store")
    inv = 1.0 / gl.maximum(den, 1e-30)
    ainv = gl.convert_layout(inv, gl.constexpr(SliceLayout(1 if NORM else 0, ra)))
    binv = gl.convert_layout(inv, gl.constexpr(SliceLayout(1 if NORM else 0, rb)))
    a = oa.load(ra) * (ainv[:, None] if NORM else ainv[None, :])
    b = ob.load(rb) * (binv[:, None] if NORM else binv[None, :])
    a = gl.convert_layout(a if NORM else gl.permute(a, (1, 0)), g)
    b = gl.convert_layout(b if NORM else gl.permute(b, (1, 0)), g)
    h = hg * H + gl.arange(0, H, layout=gl.constexpr(SliceLayout(1, g)))
    da = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, g)))
    db = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, g)))
    gl.store(out + (row * HT + h[:, None]) * 192 + da[None, :], a)
    gl.store(out + (row * HT + h[:, None]) * 192 + 64 + db[None, :], b)
    pl.exit_scope("epilogue: normalize and store")


@gluon.jit
def _pvn(i, ks, ps, oa, ob, p_ready, out_done, free, st: gl.constexpr):
    pl.enter_scope("mma: wait P")
    s = i % st
    side = i % 2
    mbarrier.wait(p_ready.index(side), (i // 2) & 1)
    pl.exit_scope("mma: wait P")
    pl.enter_scope("mma: PV issue")
    k = ks.index(s)
    p = ps.index(side)
    tcgen05_mma(p, k.slice(64, 64, dim=1), oa, use_acc=i != 0)
    tcgen05_mma(
        p,
        k.slice(128, 128, dim=1),
        ob,
        use_acc=i != 0,
        mbarriers=[out_done.index(side), free.index(s)],
    )
    pl.exit_scope("mma: PV issue")


@gluon.jit
def _mma_n(
    q,
    ks,
    ps,
    ss,
    oa,
    ob,
    ready,
    free,
    score_ready,
    p_ready,
    out_done,
    n: gl.constexpr,
    st: gl.constexpr,
):
    for i in range(n):
        pl.enter_scope("mma: wait K")
        s = i % st
        mbarrier.wait(ready.index(s), (i // st) & 1)
        pl.exit_scope("mma: wait K")
        pl.enter_scope("mma: QK issue")
        tcgen05_mma(
            q,
            ks.index(s).permute((1, 0)),
            ss.index(i % 2),
            use_acc=False,
            mbarriers=[score_ready.index(i % 2)],
        )
        pl.exit_scope("mma: QK issue")
        if i > 0:
            _pvn(i - 1, ks, ps, oa, ob, p_ready, out_done, free, st)
    _pvn(n - 1, ks, ps, oa, ob, p_ready, out_done, free, st)


@gluon.jit
def _ping(
    Q,
    DESC,
    BLOCK,
    TAB,
    REQ,
    POS,
    OUT,
    C,
    HT: gl.constexpr,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    ST: gl.constexpr,
    EMU: gl.constexpr,
    NAT: gl.constexpr,
    NORM: gl.constexpr,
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
    sh: gl.constexpr = _pair(H, B) if NORM else _pair(B, H)
    ash: gl.constexpr = _pair(H, 64) if NORM else _pair(64, H)
    bsh: gl.constexpr = _pair(H, 128) if NORM else _pair(128, H)
    if NORM:
        p = allocate_tensor_memory(gl.float8e4nv, [2, H, B], TensorMemoryLayout(sh, 1))
    else:
        p = gl.allocate_shared_memory(
            gl.float8e4nv, [2, B, H], NVMMASharedLayout(64, 8, transposed=True)
        )
    ss = allocate_tensor_memory(gl.float32, [2, sh[0], sh[1]], TensorMemoryLayout(sh, 1))
    oa = allocate_tensor_memory(gl.float32, [ash[0], ash[1]], TensorMemoryLayout(ash, 1))
    ob = allocate_tensor_memory(gl.float32, [bsh[0], bsh[1]], TensorMemoryLayout(bsh, 1))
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
            (_correct, (OUT, alpha, z, oa, ob, zr, pr, od, H, HT, n, NORM)),
            (_sm, (0, BLOCK, POS, p, ss, mx, alpha, z, sr, mr, zr, H, K, P, B, EMU, NAT, NORM)),
            (_sm, (1, BLOCK, POS, p, ss, mx, alpha, z, sr, mr, zr, H, K, P, B, EMU, NAT, NORM)),
            (_load, (DESC, BLOCK, TAB, REQ, POS, C, K, P, B, ST, k, ready, free, True)),
            (_mma_n if NORM else _mma, (q, k, p, ss, oa, ob, ready, free, sr, pr, od, n, ST)),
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


def make_launch(args, page, *, headtile=None, stages=3, emu=False, natural=False, normal=False):
    q, kv, blocks, table, req, pos, out = args
    rows, ht, d = q.shape
    h = min(headtile or ht, ht)
    desc = TensorDescriptor.from_tensor(kv, [page, 64], NVMMASharedLayout(64, 8))

    def launch():
        _ping[(rows, ht // h)](
            q,
            desc,
            blocks,
            table,
            req,
            pos,
            out,
            table.shape[1],
            ht,
            h,
            blocks.shape[1],
            page,
            128,
            stages,
            emu,
            natural,
            normal,
            num_warps=4,
            maxnreg=120,
        )
        return out

    return launch
