"""Blackwell FP8 shared-KV MQA decode and verify. Frozen Gluon candidate.

Call ``make_launch((q, kv, block_ids, table, request_id, position, out), 16)``.
All sparse indirections, causal masks, partials and merges execute on device.
H16: two-stage lookahead gather4 from a preloaded physical-page vector.
H128 saturation: independently issue disjoint 16x128B page-slice TMAs from
producer warps; one issuer feeds tensor cores; two 4-warp softmax groups own
disjoint head fragments in TMEM. 16x256b score loads limit register shuffles.
Proton scope markers are inert unless its instrumentation backend is active.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout as B,
    SliceLayout as S,
    NVMMASharedLayout as L,
)
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout as T,
    allocate_tensor_memory as talloc,
    tcgen05_mma as mma,
    tma,
)
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier as mb,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.profiler import language as pl


"""TMEM register layouts moved from a helper in Triton 3.6 to descriptor types in 3.8."""
try:
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:
    from triton.experimental import gluon
    from triton.experimental.gluon.language.nvidia.blackwell import (
        tensor_memory_descriptor_type,
    )

    @gluon.constexpr_function
    def get_tmem_reg_layout(dtype, shape, layout, num_warps):
        return tensor_memory_descriptor_type(
            dtype, shape, layout, shape
        ).get_reg_layout(num_warps=num_warps)


try:
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
    from triton.experimental import gluon

    @gluon.constexpr_function
    def get_layout_variant(dtype, shape, layout, num_warps, variant):
        return get_tmem_reg_layout(
            dtype, shape, layout, num_warps=num_warps, instr_variant=variant
        )
except ImportError:
    from triton.experimental import gluon
    from triton.experimental.gluon.language.nvidia.blackwell import (
        tensor_memory_descriptor_type,
    )

    @gluon.constexpr_function
    def get_layout_variant(dtype, shape, layout, num_warps, variant):
        return tensor_memory_descriptor_type(
            dtype, shape, layout, shape
        ).get_reg_layout(num_warps=num_warps, instr_variant=variant)


@triton.jit
def _reduce(PART, STATS, OUT, H: tl.constexpr, NS: tl.constexpr, BD: tl.constexpr):
    pl.enter_scope("merge_weight_and_sum")
    r = tl.program_id(1)
    h = tl.program_id(0)
    d = tl.program_id(2) * BD + tl.arange(0, BD)
    sp = tl.arange(0, NS)
    off = (r * NS + sp) * 2 * H + h
    m = tl.load(STATS + off)
    z = tl.load(STATS + off + H)
    w = tl.exp2(m - tl.max(m, 0))
    denom = tl.maximum(tl.sum(w * z, 0), 1e-30)
    v = tl.load(
        PART + (((r * NS + sp) * H + h).to(tl.int64) * 192)[:, None] + d[None, :],
        d[None, :] < 192,
        other=0,
    )
    tl.store(
        OUT + (r * H + h) * 192 + d,
        tl.sum(w[:, None] * v.to(tl.float32), 0) / denom,
        d < 192,
    )
    pl.exit_scope("merge_weight_and_sum")


@gluon.jit
def _tiny(
    Q,
    KV,
    DESC,
    BLK,
    TAB,
    REQ,
    POS,
    PART,
    STATS,
    C,
    H: gl.constexpr,
    BH: gl.constexpr,
    K: gl.constexpr,
    M: gl.constexpr,
    NS: gl.constexpr,
    LOAD: gl.constexpr,
    SOFT: gl.constexpr,
):
    sp = gl.program_id(0)
    hg = gl.program_id(1)
    r = gl.program_id(2)
    reg: gl.constexpr = B([1, 16], [4, 8], [4, 1], [1, 0])
    idx: gl.constexpr = S(0, B([1, 4], [32, 1], [1, 4], [1, 0]))
    lay: gl.constexpr = L(128, 8)
    sl: gl.constexpr = T((M, BH), 1)
    al: gl.constexpr = T((64, BH), 1)
    bl: gl.constexpr = T((128, BH), 1)
    rs: gl.constexpr = get_tmem_reg_layout(gl.float32, (M, BH), sl, num_warps=4)
    ra: gl.constexpr = get_tmem_reg_layout(gl.float32, (64, BH), al, num_warps=4)
    rb: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, BH), bl, num_warps=4)
    sf: gl.constexpr = B([2, 1], [8, 4], [4, 1], [0, 1])
    q = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], lay)
    k = gl.allocate_shared_memory(gl.float8e4nv, [M, 256], lay)
    p = gl.allocate_shared_memory(gl.float8e4nv, [M, BH], L(64, 8, transposed=True))
    st = talloc(gl.float32, [M, BH], sl)
    oa = talloc(gl.float32, [64, BH], al)
    ob = talloc(gl.float32, [128, BH], bl)
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, reg)))
    lb = gl.allocate_shared_memory(gl.int64, [1], mb.MBarrierLayout())
    mb.init(lb, count=1)
    mm = gl.allocate_shared_memory(gl.int64, [1], mb.MBarrierLayout())
    mb.init(mm, count=1)
    pos = gl.load(POS + r)
    req = gl.load(REQ + r)
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(S(0, sf)))
    z = gl.full((BH,), 0.0, gl.float32, layout=gl.constexpr(S(0, sf)))
    NT: gl.constexpr = triton.cdiv(triton.cdiv(K * 16, M), NS)
    for it in range(NT):
        pl.enter_scope("index_and_gather")
        t = sp * NT + it
        j = t * M + gl.arange(0, M, layout=gl.constexpr(idx))
        b = gl.load(BLK + r * K + j // 16, j < K * 16, other=-1)
        valid = (b >= 0) & (b * 16 + j % 16 <= pos)
        mb.expect(lb, M * 256)
        phy = gl.load(TAB + req * C + b, b >= 0, other=-1) * 16 + j % 16
        tma.async_gather(DESC, phy, 0, lb, k)
        if it == 0:
            q.store(gl.load(Q + (r * H + h[:, None]) * 256 + d[None, :]))
            fence_async_shared()
        pl.exit_scope("index_and_gather")
        pl.enter_scope("wait_gather")
        mb.wait(lb, it & 1)
        pl.exit_scope("wait_gather")
        pl.enter_scope("QK_wait")
        mma(k, q.permute((1, 0)), st, use_acc=False, mbarriers=[mm])
        mb.wait(mm, 0)
        pl.exit_scope("QK_wait")
        pl.enter_scope("softmax")
        x = gl.convert_layout(st.load(rs), sf) * (1.4426950408889634 / 16.0)
        x = gl.where(
            gl.convert_layout(valid, gl.constexpr(S(1, sf)))[:, None], x, -float("inf")
        )
        mx = gl.maximum(gl.max(x, 0), -1e30)
        if NT == 1:
            m = mx
        elif it == 0:
            m = mx
        elif gl.max((mx > m + 4.0).to(gl.int32), 0):
            new = gl.maximum(m, mx)
            a = gl.exp2(m - new)
            m = new
            z *= a
            oa.store(
                oa.load(ra) * gl.convert_layout(a, gl.constexpr(S(0, ra)))[None, :]
            )
            ob.store(
                ob.load(rb) * gl.convert_layout(a, gl.constexpr(S(0, rb)))[None, :]
            )
        pr = gl.exp2(x - m[None, :])
        z += gl.sum(pr, 0)
        p.store(pr.to(gl.float8e4nv))
        fence_async_shared()
        pl.exit_scope("softmax")
        pl.enter_scope("PV_wait")
        mma(k.slice(64, 64, dim=1).permute((1, 0)), p, oa, use_acc=it != 0)
        mma(
            k.slice(128, 128, dim=1).permute((1, 0)),
            p,
            ob,
            use_acc=it != 0,
            mbarriers=[mm],
        )
        mb.wait(mm, 1)
        pl.exit_scope("PV_wait")
    a = oa.load(ra)
    v = ob.load(rb)
    if NS == 1:
        inv = 1.0 / gl.maximum(z, 1e-30)
        a *= gl.convert_layout(inv, gl.constexpr(S(0, ra)))[None, :]
        v *= gl.convert_layout(inv, gl.constexpr(S(0, rb)))[None, :]
    a = gl.convert_layout(gl.permute(a, (1, 0)), reg)
    v = gl.convert_layout(gl.permute(v, (1, 0)), reg)
    dv64 = gl.arange(0, 64, layout=gl.constexpr(S(0, reg)))
    dv128 = gl.arange(0, 128, layout=gl.constexpr(S(0, reg)))
    base = ((r * NS + sp) * H + h[:, None]).to(gl.int64) * 192
    gl.store(PART + base + dv64[None, :], a)
    gl.store(PART + base + 64 + dv128[None, :], v)
    if NS != 1:
        hs = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(0, sf)))
        off = (r * NS + sp) * 2 * H + hs
        gl.store(STATS + off, m)
        gl.store(STATS + off + H, z)
    mb.invalidate(lb)
    mb.invalidate(mm)


@gluon.jit
def _stage(
    DESC,
    BLK,
    TAB,
    req,
    C,
    pages,
    sp,
    it,
    r,
    ks,
    bars,
    K: gl.constexpr,
    M: gl.constexpr,
    NT: gl.constexpr,
    LOAD: gl.constexpr,
    ST: gl.constexpr,
):
    slot = it % ST
    lb = bars.index(slot)
    k = ks.index(slot)
    t = sp * NT + it
    mb.expect(lb, M * 256)
    idx: gl.constexpr = S(0, B([1, 4], [32, 1], [1, 4], [1, 0]))
    pg: gl.constexpr = B([1], [32], [4], [0])
    within = gl.arange(0, M, layout=gl.constexpr(pg))
    vl = gl.gather(pages, it * (M // 16) + within // 16, axis=0) * 16 + within % 16
    phy = gl.convert_layout(vl, idx)
    tma.async_gather(DESC, phy, 0, lb, k)


@gluon.jit
def _pipe(
    Q,
    KV,
    DESC,
    BLK,
    TAB,
    REQ,
    POS,
    PART,
    STATS,
    C,
    H: gl.constexpr,
    BH: gl.constexpr,
    K: gl.constexpr,
    M: gl.constexpr,
    NS: gl.constexpr,
    LOAD: gl.constexpr,
    SOFT: gl.constexpr,
    ST: gl.constexpr,
):
    sp = gl.program_id(0)
    hg = gl.program_id(1)
    r = gl.program_id(2)
    reg: gl.constexpr = B([1, 16], [4, 8], [4, 1], [1, 0])
    idx: gl.constexpr = S(0, B([1, 4], [32, 1], [1, 4], [1, 0]))
    lay: gl.constexpr = L(128, 8)
    sl: gl.constexpr = T((M, BH), 1)
    al: gl.constexpr = T((64, BH), 1)
    bl: gl.constexpr = T((128, BH), 1)
    rs: gl.constexpr = get_tmem_reg_layout(gl.float32, (M, BH), sl, num_warps=4)
    ra: gl.constexpr = get_tmem_reg_layout(gl.float32, (64, BH), al, num_warps=4)
    rb: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, BH), bl, num_warps=4)
    sf: gl.constexpr = B([2, 1], [8, 4], [4, 1], [0, 1])
    q = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], lay)
    ks = gl.allocate_shared_memory(gl.float8e4nv, [ST, M, 256], lay)
    p = gl.allocate_shared_memory(gl.float8e4nv, [M, BH], L(64, 8, transposed=True))
    st = talloc(gl.float32, [M, BH], sl)
    oa = talloc(gl.float32, [64, BH], al)
    ob = talloc(gl.float32, [128, BH], bl)
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, reg)))
    lbs = gl.allocate_shared_memory(gl.int64, [ST, 1], mb.MBarrierLayout())
    for stage in gl.static_range(ST):
        mb.init(lbs.index(stage), count=1)
    mm = gl.allocate_shared_memory(gl.int64, [1], mb.MBarrierLayout())
    mb.init(mm, count=1)
    pos = gl.load(POS + r)
    req = gl.load(REQ + r)
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(S(0, sf)))
    z = gl.full((BH,), 0.0, gl.float32, layout=gl.constexpr(S(0, sf)))
    NT: gl.constexpr = triton.cdiv(triton.cdiv(K * 16, M), NS)
    pg: gl.constexpr = B([1], [32], [4], [0])
    PAGES: gl.constexpr = NT * (M // 16)
    col = sp * PAGES + gl.arange(
        0, triton.next_power_of_2(PAGES), layout=gl.constexpr(pg)
    )
    logical = gl.load(BLK + r * K + col, col < K, other=-1)
    pages = gl.load(TAB + req * C + logical, logical >= 0, other=-1)
    pl.enter_scope("prefetch_prologue")
    for n in gl.static_range(min(ST - 1, NT)):
        _stage(DESC, BLK, TAB, req, C, pages, sp, n, r, ks, lbs, K, M, NT, 4, ST)
    q.store(gl.load(Q + (r * H + h[:, None]) * 256 + d[None, :]))
    fence_async_shared()
    pl.exit_scope("prefetch_prologue")
    for it in range(NT):
        if it + ST - 1 < NT:
            pl.enter_scope("lookahead_gather")
            _stage(
                DESC,
                BLK,
                TAB,
                req,
                C,
                pages,
                sp,
                it + ST - 1,
                r,
                ks,
                lbs,
                K,
                M,
                NT,
                4,
                ST,
            )
            pl.exit_scope("lookahead_gather")
        t = sp * NT + it
        j = t * M + gl.arange(0, M, layout=gl.constexpr(idx))
        b = gl.load(BLK + r * K + j // 16, j // 16 < K, other=-1)
        valid = (b >= 0) & (b * 16 + j % 16 <= pos)
        k = ks.index(it % ST)
        pl.enter_scope("wait_gather")
        mb.wait(lbs.index(it % ST), it // ST & 1)
        pl.exit_scope("wait_gather")
        pl.enter_scope("QK_wait")
        mma(k, q.permute((1, 0)), st, use_acc=False, mbarriers=[mm])
        mb.wait(mm, 0)
        pl.exit_scope("QK_wait")
        pl.enter_scope("softmax")
        x = gl.convert_layout(st.load(rs), sf) * (1.4426950408889634 / 16.0)
        x = gl.where(
            gl.convert_layout(valid, gl.constexpr(S(1, sf)))[:, None], x, -float("inf")
        )
        mx = gl.maximum(gl.max(x, 0), -1e30)
        if NT == 1:
            m = mx
        elif it == 0:
            m = mx
        elif gl.max((mx > m + 4.0).to(gl.int32), 0):
            new = gl.maximum(m, mx)
            a = gl.exp2(m - new)
            m = new
            z *= a
            oa.store(
                oa.load(ra) * gl.convert_layout(a, gl.constexpr(S(0, ra)))[None, :]
            )
            ob.store(
                ob.load(rb) * gl.convert_layout(a, gl.constexpr(S(0, rb)))[None, :]
            )
        pr = gl.exp2(x - m[None, :])
        z += gl.sum(pr, 0)
        p.store(pr.to(gl.float8e4nv))
        fence_async_shared()
        pl.exit_scope("softmax")
        pl.enter_scope("PV_wait")
        mma(k.slice(64, 64, dim=1).permute((1, 0)), p, oa, use_acc=it != 0)
        mma(
            k.slice(128, 128, dim=1).permute((1, 0)),
            p,
            ob,
            use_acc=it != 0,
            mbarriers=[mm],
        )
        mb.wait(mm, 1)
        pl.exit_scope("PV_wait")
    a = oa.load(ra)
    v = ob.load(rb)
    if NS == 1:
        inv = 1.0 / gl.maximum(z, 1e-30)
        a *= gl.convert_layout(inv, gl.constexpr(S(0, ra)))[None, :]
        v *= gl.convert_layout(inv, gl.constexpr(S(0, rb)))[None, :]
    a = gl.convert_layout(gl.permute(a, (1, 0)), reg)
    v = gl.convert_layout(gl.permute(v, (1, 0)), reg)
    dv64 = gl.arange(0, 64, layout=gl.constexpr(S(0, reg)))
    dv128 = gl.arange(0, 128, layout=gl.constexpr(S(0, reg)))
    base = ((r * NS + sp) * H + h[:, None]).to(gl.int64) * 192
    gl.store(PART + base + dv64[None, :], a)
    gl.store(PART + base + 64 + dv128[None, :], v)
    if NS != 1:
        hs = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(0, sf)))
        off = (r * NS + sp) * 2 * H + hs
        gl.store(STATS + off, m)
        gl.store(STATS + off + H, z)
    for stage in gl.static_range(ST):
        mb.invalidate(lbs.index(stage))
    mb.invalidate(mm)


@gluon.jit
def _pv(i, k, p, oa, ob, pr, od, free, NST: gl.constexpr):
    s = i % NST
    side = i % 2
    pl.enter_scope("issuer_wait_probability")
    mb.wait(pr.index(side), i // 2 & 1)
    pl.exit_scope("issuer_wait_probability")
    ki = k.index(s)
    pi = p.index(side)
    pl.enter_scope("issuer_PV")
    mma(ki.slice(64, 64, dim=1).permute((1, 0)), pi, oa, use_acc=i != 0)
    mma(
        ki.slice(128, 128, dim=1).permute((1, 0)),
        pi,
        ob,
        use_acc=i != 0,
        mbarriers=[od.index(side), free.index(s)],
    )
    pl.exit_scope("issuer_PV")


@gluon.jit
def _issuer(
    q, k, p, st, oa, ob, ready, free, sr, pr, od, NT: gl.constexpr, NST: gl.constexpr
):
    for i in range(NT):
        s = i % NST
        pl.enter_scope("issuer_wait_KV")
        mb.wait(ready.index(s), i // NST & 1)
        pl.exit_scope("issuer_wait_KV")
        pl.enter_scope("issuer_QK")
        mma(
            k.index(s),
            q.permute((1, 0)),
            st.index(i % 2),
            use_acc=False,
            mbarriers=[sr.index(i % 2)],
        )
        pl.exit_scope("issuer_QK")
        if i > 0:
            _pv(i - 1, k, p, oa, ob, pr, od, free, NST)
    _pv(NT - 1, k, p, oa, ob, pr, od, free, NST)


@gluon.jit
def _tma(
    desc,
    BLK,
    TAB,
    REQ,
    C,
    k,
    rd,
    free,
    K: gl.constexpr,
    M: gl.constexpr,
    NT: gl.constexpr,
    NST: gl.constexpr,
    LOAD: gl.constexpr,
):
    r = gl.program_id(2)
    sp = gl.program_id(0)
    req = gl.load(REQ + r)
    pg: gl.constexpr = B([1], [32], [gl.num_warps()], [0])
    ix: gl.constexpr = S(0, B([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
    np: gl.constexpr = NT * M // 16
    allcol = sp * np + gl.arange(0, triton.next_power_of_2(np), layout=gl.constexpr(pg))
    logical = gl.load(BLK + r * K + allcol, allcol < K, other=-1)
    physical = gl.load(TAB + req * C + logical, logical >= 0, other=-1)
    for i in range(NT):
        j = gl.arange(0, M, layout=gl.constexpr(pg))
        s = i % NST
        phase = i // NST & 1
        pl.enter_scope("producer_wait_free")
        mb.wait(free.index(s), phase ^ 1)
        pl.exit_scope("producer_wait_free")
        pl.enter_scope("producer_gather")
        mb.expect(rd.index(s), M * 256)
        for pos in gl.static_range(M // 16):
            pick = gl.full((1,), i * (M // 16) + pos, gl.int32, layout=gl.constexpr(pg))
            page = gl.sum(gl.gather(physical, pick, axis=0), 0)
            for d in gl.static_range(2):
                tma.async_copy_global_to_shared(
                    desc,
                    [page * 16, d * 128],
                    rd.index(s),
                    k.index(s).slice(d * 128, 128, dim=1).slice(pos * 16, 16, dim=0),
                )
        pl.exit_scope("producer_gather")


@gluon.jit
def _compute(
    q,
    ks,
    p,
    st,
    oa,
    ob,
    BLK,
    POS,
    PART,
    STATS,
    rd,
    free,
    mm,
    H: gl.constexpr,
    BH: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    NS: gl.constexpr,
    NT: gl.constexpr,
    NST: gl.constexpr,
    SOFT: gl.constexpr,
):
    r = gl.program_id(2)
    sp = gl.program_id(0)
    hg = gl.program_id(1)
    pos = gl.load(POS + r)
    reg: gl.constexpr = B([1, 8], [4, 8], [4, 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    rs: gl.constexpr = get_layout_variant(
        gl.float32, (M, BH), T((M, BH), 1), num_warps=4, variant="16x256b"
    )
    ra: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (64, BH), T((64, BH), 1), num_warps=4
    )
    rb: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, BH), T((128, BH), 1), num_warps=4
    )
    sf: gl.constexpr = rs
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(S(0, sf)))
    z = gl.full((BH,), 0.0, gl.float32, layout=gl.constexpr(S(0, sf)))
    for it in range(NT):
        s = it % NST
        phase = it // NST & 1
        k = ks.index(s)
        j = (sp * NT + it) * M + gl.arange(0, M, layout=gl.constexpr(S(1, sf)))
        b = gl.load(BLK + r * K + j // 16, j // 16 < K, other=-1)
        valid = (b >= 0) & (b * 16 + j % 16 <= pos)
        pl.enter_scope("consumer_wait_KV")
        mb.wait(rd.index(s), phase)
        pl.exit_scope("consumer_wait_KV")
        pl.enter_scope("consumer_QK")
        mma(k, q.permute((1, 0)), st, use_acc=False, mbarriers=[mm])
        mb.wait(mm, 0)
        pl.exit_scope("consumer_QK")
        pl.enter_scope("softmax")
        x = gl.where(
            valid[:, None],
            gl.convert_layout(st.load(rs), sf) * (1.4426950408889634 / 16.0),
            -float("inf"),
        )
        mx = gl.maximum(gl.max(x, 0), -1e30)
        if it == 0:
            m = mx
        elif gl.max((mx > m + 4.0).to(gl.int32), 0):
            pl.enter_scope("correction")
            new = gl.maximum(mx, m)
            alpha = gl.exp2(m - new)
            m = new
            z *= alpha
            oa.store(
                oa.load(ra) * gl.convert_layout(alpha, gl.constexpr(S(0, ra)))[None, :]
            )
            ob.store(
                ob.load(rb) * gl.convert_layout(alpha, gl.constexpr(S(0, rb)))[None, :]
            )
            pl.exit_scope("correction")
        v = gl.exp2(x - m[None, :])
        z += gl.sum(v, 0)
        p.store(v.to(gl.float8e4nv))
        fence_async_shared()
        pl.exit_scope("softmax")
        pl.enter_scope("consumer_PV")
        mma(k.slice(64, 64, dim=1).permute((1, 0)), p, oa, use_acc=it != 0)
        mma(
            k.slice(128, 128, dim=1).permute((1, 0)),
            p,
            ob,
            use_acc=it != 0,
            mbarriers=[mm, free.index(s)],
        )
        mb.wait(mm, 1)
        pl.exit_scope("consumer_PV")
    pl.enter_scope("epilogue")
    a = oa.load(ra)
    v = ob.load(rb)
    if NS == 1:
        inv = 1.0 / gl.maximum(z, 1e-30)
        a *= gl.convert_layout(inv, gl.constexpr(S(0, ra)))[None, :]
        v *= gl.convert_layout(inv, gl.constexpr(S(0, rb)))[None, :]
    a = gl.convert_layout(gl.permute(a, (1, 0)), reg)
    v = gl.convert_layout(gl.permute(v, (1, 0)), reg)
    dv64 = gl.arange(0, 64, layout=gl.constexpr(S(0, reg)))
    dv128 = gl.arange(0, 128, layout=gl.constexpr(S(0, reg)))
    base = ((r * NS + sp) * H + h[:, None]).to(gl.int64) * 192
    gl.store(PART + base + dv64[None, :], a)
    gl.store(PART + base + 64 + dv128[None, :], v)
    if NS != 1:
        hs = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(0, sf)))
        off = (r * NS + sp) * 2 * H + hs
        gl.store(STATS + off, m)
        gl.store(STATS + off + H, z)
    pl.exit_scope("epilogue")


@gluon.jit
def _hd(
    Q,
    DESC,
    BLK,
    TAB,
    REQ,
    POS,
    PART,
    STATS,
    C,
    H: gl.constexpr,
    BH: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    NS: gl.constexpr,
    LOAD: gl.constexpr,
    SOFT: gl.constexpr,
    NST: gl.constexpr,
    PW: gl.constexpr,
):
    r = gl.program_id(2)
    hg = gl.program_id(1)
    NT: gl.constexpr = triton.cdiv(triton.cdiv(K * 16, M), NS)
    reg: gl.constexpr = B([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, reg)))
    lay: gl.constexpr = L(128, 8)
    q = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], lay)
    q.store(gl.load(Q + (r * H + h[:, None]) * 256 + d[None, :]))
    fence_async_shared()
    k = gl.allocate_shared_memory(gl.float8e4nv, [NST, M, 256], lay)
    p = gl.allocate_shared_memory(gl.float8e4nv, [M, BH], L(64, 8, transposed=True))
    st = talloc(gl.float32, [M, BH], T((M, BH), 1))
    oa = talloc(gl.float32, [64, BH], T((64, BH), 1))
    ob = talloc(gl.float32, [128, BH], T((128, BH), 1))
    bl: gl.constexpr = mb.MBarrierLayout()
    ready = gl.allocate_shared_memory(gl.int64, [NST, 1], bl)
    free = gl.allocate_shared_memory(gl.int64, [NST, 1], bl)
    mm = gl.allocate_shared_memory(gl.int64, [1], bl)
    mb.init(mm, count=1)
    for i in gl.static_range(NST):
        mb.init(ready.index(i), count=1)
        mb.init(free.index(i), count=1)
    gl.warp_specialize(
        [
            (
                _compute,
                (
                    q,
                    k,
                    p,
                    st,
                    oa,
                    ob,
                    BLK,
                    POS,
                    PART,
                    STATS,
                    ready,
                    free,
                    mm,
                    H,
                    BH,
                    M,
                    K,
                    NS,
                    NT,
                    NST,
                    2,
                ),
            ),
            (_tma, (DESC, BLK, TAB, REQ, C, k, ready, free, K, M, NT, NST, 1)),
        ],
        [1],
        [48],
    )
    mb.invalidate(mm)
    for i in gl.static_range(NST):
        mb.invalidate(ready.index(i))
        mb.invalidate(free.index(i))


@gluon.jit
def _fetch(
    DESC,
    BLK,
    TAB,
    REQ,
    C,
    dest,
    ready,
    free,
    K: gl.constexpr,
    M: gl.constexpr,
    NT: gl.constexpr,
    NST: gl.constexpr,
    LOAD: gl.constexpr,
    NP: gl.constexpr,
    IP: gl.constexpr,
):
    r = gl.program_id(2)
    sp = gl.program_id(0)
    req = gl.load(REQ + r)
    ix: gl.constexpr = S(0, B([1, 4], [32, 1], [1, 1], [1, 0]))
    width: gl.constexpr = 128
    pg: gl.constexpr = B([1], [32], [1], [0])
    PAGES: gl.constexpr = NT * (M // 16)
    allcol = sp * PAGES + gl.arange(
        0, triton.next_power_of_2(PAGES), layout=gl.constexpr(pg)
    )
    logid = gl.load(BLK + r * K + allcol, allcol < K, other=-1)
    phys = gl.load(TAB + req * C + logid, logid >= 0, other=-1)
    for i in range(NT):
        s = i % NST
        phase = i // NST & 1
        t = sp * NT + i
        sm = dest.index(s)
        bar = ready.index(s)
        pl.enter_scope("producer_wait_free")
        mb.wait(free.index(s), phase ^ 1)
        pl.exit_scope("producer_wait_free")
        pl.enter_scope("producer_index_and_TMA")
        mb.expect(bar, M * 256 // 2)
        for jg in gl.static_range(M // 16 // 2):
            a = IP * (M // 16 // 2) + jg
            pick = gl.full((1,), i * (M // 16) + a, gl.int32, layout=gl.constexpr(pg))
            page = gl.sum(gl.gather(phys, pick, axis=0), 0)
            for d in gl.static_range(256 // width):
                tma.async_copy_global_to_shared(
                    DESC,
                    [page * 16, d * width],
                    bar,
                    sm.slice(d * width, width, dim=1).slice(
                        (IP * (M // 16 // 2) + jg) * 16, 16, dim=0
                    ),
                )
        pl.exit_scope("producer_index_and_TMA")


@gluon.jit
def _soft(
    BLK,
    POS,
    PART,
    STATS,
    ps,
    st,
    oa,
    ob,
    sr,
    pr,
    od,
    H: gl.constexpr,
    BH: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    NT: gl.constexpr,
    NS: gl.constexpr,
    SOFT: gl.constexpr,
    GROUP: gl.constexpr,
    GROUPS: gl.constexpr,
):
    r = gl.program_id(2)
    hg = gl.program_id(1)
    sp = gl.program_id(0)
    pos = gl.load(POS + r)
    form: gl.constexpr = 2 % 8
    var: gl.constexpr = "16x256b" if form == 2 else "16x128b" if form == 3 else "32x32b"
    rs: gl.constexpr = get_layout_variant(
        gl.float32, (M, BH), T((M, BH), 1), num_warps=gl.num_warps(), variant=var
    )
    ra: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (64, BH), T((64, BH), 1), num_warps=gl.num_warps()
    )
    rb: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, BH), T((128, BH), 1), num_warps=gl.num_warps()
    )
    sf: gl.constexpr = (
        rs
        if form == 1 or form == 2 or form == 3
        else B([2, 1], [32, 1], [1, gl.num_warps()], [0, 1])
        if form == 4
        else B([2, 1], [8, 4], [gl.num_warps(), 1], [0, 1])
    )
    reg: gl.constexpr = B([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = (hg * 2 + GROUP) * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    aa = oa.slice(GROUP * BH, BH)
    bb = ob.slice(GROUP * BH, BH)
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(S(0, sf)))
    z = gl.full((BH,), 0.0, gl.float32, layout=gl.constexpr(S(0, sf)))
    for i in range(NT):
        side = i % 2
        phase = i // 2 & 1
        j = (sp * NT + i) * M + gl.arange(0, M, layout=gl.constexpr(S(1, sf)))
        b = gl.load(BLK + r * K + j // 16, j // 16 < K, other=-1)
        valid = (b >= 0) & (b * 16 + j % 16 <= pos)
        pl.enter_scope("soft_wait_QK")
        mb.wait(sr.index(side), phase)
        pl.exit_scope("soft_wait_QK")
        pl.enter_scope("softmax")
        x = gl.convert_layout(st.index(side).slice(GROUP * BH, BH).load(rs), sf) * (
            1.4426950408889634 / 16.0
        )
        x = gl.where(valid[:, None], x, -float("inf"))
        mx = gl.maximum(m, gl.max(x, 0))
        correct = gl.max((mx > m + 4.0).to(gl.int32), 0) != 0
        new = gl.where(correct, mx, m)
        alpha = gl.exp2(m - new)
        m = new
        val = gl.exp2(x - m[None, :])
        z = z * alpha + gl.sum(val, 0)
        ps.index(side).slice(GROUP * BH, BH, dim=1).store(val.to(gl.float8e4nv))
        fence_async_shared()
        pl.exit_scope("softmax")
        if i > 0 and correct:
            pl.enter_scope("output_rescale")
            mb.wait(od.index((i - 1) % 2), (i - 1) // 2 & 1)
            aa.store(
                aa.load(ra) * gl.convert_layout(alpha, gl.constexpr(S(0, ra)))[None, :]
            )
            bb.store(
                bb.load(rb) * gl.convert_layout(alpha, gl.constexpr(S(0, rb)))[None, :]
            )
            pl.exit_scope("output_rescale")
        mb.arrive(pr.index(side), count=1)
    pl.enter_scope("soft_wait_final_PV")
    mb.wait(od.index((NT - 1) % 2), (NT - 1) // 2 & 1)
    pl.exit_scope("soft_wait_final_PV")
    pl.enter_scope("output_write")
    a = aa.load(ra)
    v = bb.load(rb)
    if NS == 1:
        inv = 1.0 / gl.maximum(z, 1e-30)
        a *= gl.convert_layout(inv, gl.constexpr(S(0, ra)))[None, :]
        v *= gl.convert_layout(inv, gl.constexpr(S(0, rb)))[None, :]
    a = gl.convert_layout(gl.permute(a, (1, 0)), reg)
    v = gl.convert_layout(gl.permute(v, (1, 0)), reg)
    d64 = gl.arange(0, 64, layout=gl.constexpr(S(0, reg)))
    d128 = gl.arange(0, 128, layout=gl.constexpr(S(0, reg)))
    base = ((r * NS + sp) * H + h[:, None]).to(gl.int64) * 192
    gl.store(PART + base + d64[None, :], a)
    gl.store(PART + base + 64 + d128[None, :], v)
    if NS > 1:
        hs = (hg * 2 + GROUP) * BH + gl.arange(0, BH, layout=gl.constexpr(S(0, sf)))
        off = (r * NS + sp) * 2 * H + hs
        gl.store(STATS + off, m)
        gl.store(STATS + off + H, z)
    pl.exit_scope("output_write")


@gluon.jit
def _opt(
    Q,
    DESC,
    BLK,
    TAB,
    REQ,
    POS,
    PART,
    STATS,
    C,
    H: gl.constexpr,
    BH: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    NS: gl.constexpr,
    LOAD: gl.constexpr,
    SOFT: gl.constexpr,
    NST: gl.constexpr,
    GROUPS: gl.constexpr,
    NP: gl.constexpr,
):
    r = gl.program_id(2)
    hg = gl.program_id(1)
    NT: gl.constexpr = triton.cdiv(triton.cdiv(K * 16, M), NS)
    reg: gl.constexpr = B([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, reg)))
    lay: gl.constexpr = L(128, 8)
    q = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], lay)
    q.store(gl.load(Q + (r * H + h[:, None]) * 256 + d[None, :]))
    fence_async_shared()
    k = gl.allocate_shared_memory(gl.float8e4nv, [NST, M, 256], lay)
    p = gl.allocate_shared_memory(gl.float8e4nv, [2, M, BH], L(64, 8, transposed=True))
    st = talloc(gl.float32, [2, M, BH], T((M, BH), 1))
    oa = talloc(gl.float32, [64, BH], T((64, BH), 1))
    ob = talloc(gl.float32, [128, BH], T((128, BH), 1))
    bl: gl.constexpr = mb.MBarrierLayout()
    ready = gl.allocate_shared_memory(gl.int64, [NST, 1], bl)
    free = gl.allocate_shared_memory(gl.int64, [NST, 1], bl)
    sr = gl.allocate_shared_memory(gl.int64, [2, 1], bl)
    pr = gl.allocate_shared_memory(gl.int64, [2, 1], bl)
    od = gl.allocate_shared_memory(gl.int64, [2, 1], bl)
    for i in gl.static_range(NST):
        mb.init(ready.index(i), count=2)
        mb.init(free.index(i), count=1)
    for i in gl.static_range(2):
        mb.init(sr.index(i), count=1)
        mb.init(pr.index(i), count=2)
        mb.init(od.index(i), count=1)
    gl.warp_specialize(
        [
            (
                _soft,
                (
                    BLK,
                    POS,
                    PART,
                    STATS,
                    p,
                    st,
                    oa,
                    ob,
                    sr,
                    pr,
                    od,
                    H,
                    BH // 2,
                    M,
                    K,
                    NT,
                    NS,
                    2,
                    0,
                    2,
                ),
            ),
            (
                _soft,
                (
                    BLK,
                    POS,
                    PART,
                    STATS,
                    p,
                    st,
                    oa,
                    ob,
                    sr,
                    pr,
                    od,
                    H,
                    BH // 2,
                    M,
                    K,
                    NT,
                    NS,
                    2,
                    1,
                    2,
                ),
            ),
            (_fetch, (DESC, BLK, TAB, REQ, C, k, ready, free, K, M, NT, NST, 7, 2, 0)),
            (_fetch, (DESC, BLK, TAB, REQ, C, k, ready, free, K, M, NT, NST, 7, 2, 1)),
            (_issuer, (q, k, p, st, oa, ob, ready, free, sr, pr, od, NT, NST)),
        ],
        [4, 1, 1, 1],
        [144, 32, 32, 32],
    )
    for i in gl.static_range(NST):
        mb.invalidate(ready.index(i))
        mb.invalidate(free.index(i))
    for i in gl.static_range(2):
        mb.invalidate(sr.index(i))
        mb.invalidate(pr.index(i))
        mb.invalidate(od.index(i))


@gluon.jit
def _soft16(
    BLK,
    POS,
    PART,
    STATS,
    ps,
    st,
    oa,
    ob,
    sr,
    pr,
    od,
    H: gl.constexpr,
    BH: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    NT: gl.constexpr,
    NS: gl.constexpr,
    SOFT: gl.constexpr,
):
    r = gl.program_id(2)
    hg = gl.program_id(1)
    sp = gl.program_id(0)
    pos = gl.load(POS + r)
    rs: gl.constexpr = get_layout_variant(
        gl.float32,
        (M, BH),
        T((M, BH), 1),
        num_warps=gl.num_warps(),
        variant="16x256b" if SOFT == 2 else "32x32b",
    )
    ra: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (64, BH), T((64, BH), 1), num_warps=gl.num_warps()
    )
    rb: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, BH), T((128, BH), 1), num_warps=gl.num_warps()
    )
    sf: gl.constexpr = (
        rs if SOFT >= 1 else B([2, 1], [8, 4], [gl.num_warps(), 1], [0, 1])
    )
    reg: gl.constexpr = B([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(S(0, sf)))
    z = gl.full((BH,), 0.0, gl.float32, layout=gl.constexpr(S(0, sf)))
    for i in range(NT):
        side = i % 2
        phase = i // 2 & 1
        j = (sp * NT + i) * M + gl.arange(0, M, layout=gl.constexpr(S(1, sf)))
        b = gl.load(BLK + r * K + j // 16, j // 16 < K, other=-1)
        valid = (b >= 0) & (b * 16 + j % 16 <= pos)
        pl.enter_scope("soft_wait_QK")
        mb.wait(sr.index(side), phase)
        pl.exit_scope("soft_wait_QK")
        pl.enter_scope("softmax")
        x = gl.convert_layout(st.index(side).load(rs), sf) * (1.4426950408889634 / 16.0)
        x = gl.where(valid[:, None], x, -float("inf"))
        mx = gl.maximum(m, gl.max(x, 0))
        correct = gl.max((mx > m + 4.0).to(gl.int32), 0) != 0
        new = gl.where(correct, mx, m)
        alpha = gl.exp2(m - new)
        m = new
        val = gl.exp2(x - m[None, :])
        z = z * alpha + gl.sum(val, 0)
        ps.index(side).store(val.to(gl.float8e4nv))
        fence_async_shared()
        pl.exit_scope("softmax")
        if i > 0 and correct:
            pl.enter_scope("output_rescale")
            mb.wait(od.index((i - 1) % 2), (i - 1) // 2 & 1)
            oa.store(
                oa.load(ra) * gl.convert_layout(alpha, gl.constexpr(S(0, ra)))[None, :]
            )
            ob.store(
                ob.load(rb) * gl.convert_layout(alpha, gl.constexpr(S(0, rb)))[None, :]
            )
            pl.exit_scope("output_rescale")
        mb.arrive(pr.index(side), count=1)
    pl.enter_scope("soft_wait_final_PV")
    mb.wait(od.index((NT - 1) % 2), (NT - 1) // 2 & 1)
    pl.exit_scope("soft_wait_final_PV")
    pl.enter_scope("output_write")
    a = oa.load(ra)
    v = ob.load(rb)
    if NS == 1:
        inv = 1.0 / gl.maximum(z, 1e-30)
        a *= gl.convert_layout(inv, gl.constexpr(S(0, ra)))[None, :]
        v *= gl.convert_layout(inv, gl.constexpr(S(0, rb)))[None, :]
    a = gl.convert_layout(gl.permute(a, (1, 0)), reg)
    v = gl.convert_layout(gl.permute(v, (1, 0)), reg)
    d64 = gl.arange(0, 64, layout=gl.constexpr(S(0, reg)))
    d128 = gl.arange(0, 128, layout=gl.constexpr(S(0, reg)))
    base = ((r * NS + sp) * H + h[:, None]).to(gl.int64) * 192
    gl.store(PART + base + d64[None, :], a)
    gl.store(PART + base + 64 + d128[None, :], v)
    if NS > 1:
        hs = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(0, sf)))
        off = (r * NS + sp) * 2 * H + hs
        gl.store(STATS + off, m)
        gl.store(STATS + off + H, z)
    pl.exit_scope("output_write")


@gluon.jit
def _hd3(
    Q,
    DESC,
    BLK,
    TAB,
    REQ,
    POS,
    PART,
    STATS,
    C,
    H: gl.constexpr,
    BH: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    NS: gl.constexpr,
    LOAD: gl.constexpr,
    SOFT: gl.constexpr,
    NST: gl.constexpr,
    PW: gl.constexpr,
):
    r = gl.program_id(2)
    hg = gl.program_id(1)
    NT: gl.constexpr = triton.cdiv(triton.cdiv(K * 16, M), NS)
    reg: gl.constexpr = B([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, reg)))
    lay: gl.constexpr = L(128, 8)
    q = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], lay)
    q.store(gl.load(Q + (r * H + h[:, None]) * 256 + d[None, :]))
    fence_async_shared()
    k = gl.allocate_shared_memory(gl.float8e4nv, [NST, M, 256], lay)
    p = gl.allocate_shared_memory(gl.float8e4nv, [2, M, BH], L(64, 8, transposed=True))
    st = talloc(gl.float32, [2, M, BH], T((M, BH), 1))
    oa = talloc(gl.float32, [64, BH], T((64, BH), 1))
    ob = talloc(gl.float32, [128, BH], T((128, BH), 1))
    bl: gl.constexpr = mb.MBarrierLayout()
    ready = gl.allocate_shared_memory(gl.int64, [NST, 1], bl)
    free = gl.allocate_shared_memory(gl.int64, [NST, 1], bl)
    sr = gl.allocate_shared_memory(gl.int64, [2, 1], bl)
    pr = gl.allocate_shared_memory(gl.int64, [2, 1], bl)
    od = gl.allocate_shared_memory(gl.int64, [2, 1], bl)
    for i in gl.static_range(NST):
        mb.init(ready.index(i), count=1)
        mb.init(free.index(i), count=1)
    for i in gl.static_range(2):
        mb.init(sr.index(i), count=1)
        mb.init(pr.index(i), count=1)
        mb.init(od.index(i), count=1)
    gl.warp_specialize(
        [
            (
                _soft16,
                (
                    BLK,
                    POS,
                    PART,
                    STATS,
                    p,
                    st,
                    oa,
                    ob,
                    sr,
                    pr,
                    od,
                    H,
                    BH,
                    M,
                    K,
                    NT,
                    NS,
                    SOFT,
                ),
            ),
            (_tma, (DESC, BLK, TAB, REQ, C, k, ready, free, K, M, NT, NST, LOAD)),
            (_issuer, (q, k, p, st, oa, ob, ready, free, sr, pr, od, NT, NST)),
        ],
        [PW, 1],
        [48, 32],
    )
    for i in gl.static_range(NST):
        mb.invalidate(ready.index(i))
        mb.invalidate(free.index(i))
    for i in gl.static_range(2):
        mb.invalidate(sr.index(i))
        mb.invalidate(pr.index(i))
        mb.invalidate(od.index(i))


@gluon.jit
def _m(
    P,
    Z,
    O,
    H: gl.constexpr,
    NS: gl.constexpr,
    HG: gl.constexpr,
    VEC: gl.constexpr,
    WG: gl.constexpr,
):
    r = gl.program_id(1)
    g: gl.constexpr = B([1, VEC], [1, 32], [WG, 1], [1, 0])
    hl: gl.constexpr = S(1, g)
    dl: gl.constexpr = S(0, g)
    hi = gl.program_id(0) * HG + gl.arange(0, HG, layout=gl.constexpr(hl))
    d = gl.arange(0, 256, layout=gl.constexpr(dl))
    valid = (hi[:, None] < H) & (d[None, :] < 192)
    pl.enter_scope("merge_weights")
    mx = gl.full((HG,), -1e30, gl.float32, layout=gl.constexpr(hl))
    ms = ()
    zs = ()
    for j in gl.static_range(NS):
        off = (r * NS + j) * 2 * H + hi
        m = gl.load(Z + off, hi < H, other=-1e30)
        z = gl.load(Z + off + H, hi < H, other=0.0)
        ms += (m,)
        zs += (z,)
        mx = gl.maximum(mx, m)
    ws = ()
    den = gl.full((HG,), 0.0, gl.float32, layout=gl.constexpr(hl))
    for j in gl.static_range(NS):
        w = gl.exp2(ms[j] - mx)
        den += w * zs[j]
        ws += (w,)
    inv = 1.0 / gl.maximum(den, 1e-30)
    pl.exit_scope("merge_weights")
    pl.enter_scope("merge_values")
    acc = gl.full((HG, 256), 0.0, gl.float32, layout=gl.constexpr(g))
    for j in gl.static_range(NS):
        vals = gl.load(
            P + (((r * NS + j) * H + hi).to(gl.int64) * 192)[:, None] + d[None, :],
            valid,
            other=0.0,
        ).to(gl.float32)
        acc += vals * ws[j][:, None]
    gl.store(O + ((r * H + hi) * 192)[:, None] + d[None, :], acc * inv[:, None], valid)
    pl.exit_scope("merge_values")


def shape_config(rows, h, width, sms):
    """Return (algorithm, real head tile, tokens per tile, splits)."""
    if h not in (16, 128):
        raise ValueError("expected 16 or 128 query heads")
    # On small grids there are not enough CTAs for on-SM role specialization.
    if h == 16 and width >= 64 and rows >= sms:
        return "h16_steady", 16, 128, 1
    if h == 16 or rows < 24 or width <= 8:
        bh = 16 if h == 16 or rows <= 2 else 32
        tile = 64 if h == 16 and (rows <= 2 or rows >= 3 * sms) else 128
        nt = triton.cdiv(width * 16, tile)
        ns = min(
            triton.next_power_of_2(nt),
            triton.next_power_of_2(triton.cdiv(sms, rows * (h // bh))),
        )
        return ("short" if triton.cdiv(nt, ns) == 1 else "lookahead", bh, tile, ns)
    tile = 128
    nt = triton.cdiv(width * 16, tile)
    # Spread a 1/4-empty wave; stop before partial traffic outweighs parallelism.
    ns = min(4, triton.next_power_of_2(nt)) if rows <= sms // 4 else 1
    return "specialized", 128, tile, ns


def make_launch(args, page=16):
    """Return a zero-allocation closure with all descriptors and workspace preallocated."""
    q, kv, blk, tab, req, pos, out = args
    rows, h, dim = q.shape
    if h == 16:
        from .sparse_shared_kv_gluon_h16 import make_launch as make_h16_launch

        return make_h16_launch(args, page)
    width = blk.shape[1]
    if page != 16 or dim != 256 or out.shape[-1] != 192 or not (0 < width <= 128):
        raise ValueError("expected 1..128 selected 16-token FP8 pages, D=256, DV=192")
    if any(not x.is_contiguous() for x in args):
        raise ValueError("this kernel expects contiguous input/output tensors")
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    algo, bh, m, ns = shape_config(rows, h, width, sms)
    desc = TensorDescriptor.from_tensor(
        kv, [16, 128] if algo in ("specialized", "h16_steady") else [1, 256], L(128, 8)
    )
    if ns > 1:
        part = torch.empty((rows, ns, h, 192), device=q.device, dtype=torch.bfloat16)
        stats = torch.empty((rows, ns, 2, h), device=q.device, dtype=torch.float32)
    else:
        part = stats = out
    grid = (ns, h // bh, rows)
    if algo == "h16_steady":

        def submit():
            _hd3[grid](
                q,
                desc,
                blk,
                tab,
                req,
                pos,
                part,
                stats,
                tab.shape[1],
                h,
                bh,
                m,
                width,
                ns,
                1,
                2,
                3,
                1,
                num_warps=4,
                maxnreg=120,
            )
    elif algo == "specialized":

        def submit():
            _opt[grid](
                q,
                desc,
                blk,
                tab,
                req,
                pos,
                part,
                stats,
                tab.shape[1],
                h,
                bh,
                m,
                width,
                ns,
                7,
                2,
                3,
                2,
                2,
                num_warps=4,
                maxnreg=144,
            )
    elif algo == "short":

        def submit():
            _tiny[grid](
                q,
                kv,
                desc,
                blk,
                tab,
                req,
                pos,
                part,
                stats,
                tab.shape[1],
                h,
                bh,
                width,
                m,
                ns,
                0,
                0,
                num_warps=4,
            )
    else:

        def submit():
            _pipe[grid](
                q,
                kv,
                desc,
                blk,
                tab,
                req,
                pos,
                part,
                stats,
                tab.shape[1],
                h,
                bh,
                width,
                m,
                ns,
                4,
                0,
                2,
                num_warps=4,
            )

    def merge():
        if ns > 1:
            if rows * h >= 512 and ns <= 16:
                _m[(triton.cdiv(h, 4), rows)](
                    part, stats, out, h, ns, 4, 2, 4, num_warps=4
                )
            else:
                _reduce[(h, rows, 3)](part, stats, out, h, ns, 64, num_warps=4)

    def launch():
        submit()
        merge()
        return out

    # Kept for the per-warp trace and the separately timed ledger.
    launch.partial, launch.merge, launch.ns = submit, merge, ns
    return launch
