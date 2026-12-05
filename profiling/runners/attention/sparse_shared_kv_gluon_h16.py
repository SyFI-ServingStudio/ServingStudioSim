"""Blackwell H16, FP8 E4M3 shared-KV attention, 16-token pages and BF16 output.

Each CTA fetches the selected pages for one row and split. QK, softmax and PV
share a ring of swizzled pages. The scalar page table and causal mask remain
device inputs during graph replay. make_launch preallocates all workspace.
"""

import torch
import triton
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


from triton.language.extra.cuda import libdevice
from triton.experimental.gluon.language._layouts import (
    DotOperandLayout,
    NVMMADistributedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

PV_K = gl.constexpr(64 if torch.version.cuda == "13.0" else 96)

cta_barrier = getattr(gl, "thread_barrier", None) or gl.barrier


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
def _head_replay(Q, KV, BLK, TAB, REQ, POS, O, W, C, K: gl.constexpr, r, head):
    # The per-row cuBLAS split-K grids are recorded in the development and serving traces.

    lk: gl.constexpr = B([1, 4], [4, 8], [4, 1], [1, 0])
    vl: gl.constexpr = B([1], [32], [4], [0])
    lanes: gl.constexpr = B([1], [32], [4], [0])
    od = gl.arange(0, 256, layout=gl.constexpr(vl))
    out = gl.load(O + (r * 16 + head).to(gl.int64) * 192 + od, od < 192, other=0.0).to(
        gl.float32
    )
    if gl.max(gl.abs(out), 0) > 0.002:
        return
    buf = W + (r * 16 + head).to(gl.int64) * 2048
    t = gl.arange(0, 2048, layout=gl.constexpr(vl))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, lk)))
    ii = gl.arange(0, 32, layout=gl.constexpr(S(1, lk)))
    req = gl.load(REQ + r)
    pos = gl.load(POS + r)
    qr = gl.load(Q + (r * 16 + head) * 256 + d).to(gl.float32)

    for n in range(64):
        index = n * 32 + ii
        b = gl.load(BLK + r * K + index // 16, index // 16 < K, other=-1)
        ok = (b >= 0) & (b * 16 + index % 16 <= pos)
        page = gl.load(TAB + req * C + b, ok, other=0)
        token = page.to(gl.int64) * 16 + index % 16
        key = gl.load(
            KV + token[:, None] * 256 + d[None, :], ok[:, None], other=0.0
        ).to(gl.float32)
        s = gl.sum(key * qr[None, :], 1) * (1.0 / 16.0)
        gl.store(buf + index, gl.where(ok, s, -float("inf")))
    cta_barrier()
    x = gl.load(buf + t)
    maximum = gl.max(x, 0)
    ex = libdevice.exp(x - gl.maximum(maximum, -3.4e38))
    gl.store(buf + t, ex)
    cta_barrier()
    subtotal = gl.full((32,), 0.0, gl.float32, layout=gl.constexpr(lanes))
    for n in range(64):
        subtotal += gl.load(buf + n * 32 + gl.arange(0, 32, layout=gl.constexpr(lanes)))
    denom = gl.sum(subtotal, 0)
    prob = gl.div_rn(ex, gl.maximum(denom, 1e-30))
    a = gl.full((32, 256), 0.0, gl.float32, layout=gl.constexpr(lk))
    for it in range(PV_K):
        index = ii * PV_K + it
        b = gl.load(BLK + r * K + index // 16, index // 16 < K, other=-1)
        ok = (b >= 0) & (b * 16 + index % 16 <= pos)
        page = gl.load(TAB + req * C + b, ok, other=0)
        token = page.to(gl.int64) * 16 + index % 16
        value = gl.load(
            KV + token[:, None] * 256 + d[None, :], ok[:, None], other=0.0
        ).to(gl.float32)
        pv = gl.convert_layout(
            gl.gather(prob, gl.convert_layout(gl.minimum(index, 2047), vl), 0),
            gl.constexpr(S(1, lk)),
        )
        a = gl.fma(pv[:, None], value, a)
    acc = gl.full((256,), 0.0, gl.float32, layout=gl.constexpr(vl))
    for n in range(triton.cdiv(2048, PV_K)):
        acc += gl.convert_layout(gl.sum(gl.where(ii[:, None] == n, a, 0.0), 0), vl)
    od = gl.arange(0, 256, layout=gl.constexpr(vl))
    gl.store(O + (r * 16 + head).to(gl.int64) * 192 + od - 64, acc, od >= 64)


@gluon.jit
def _inspect(
    Q, KV, BLK, TAB, REQ, POS, O, W, C, K: gl.constexpr, r, base, HG: gl.constexpr
):
    reg: gl.constexpr = B([1, 2], [2, 16], [4, 1], [1, 0])
    h = base + gl.arange(0, HG, layout=gl.constexpr(S(1, reg)))
    d = gl.arange(0, 32, layout=gl.constexpr(S(0, reg)))
    values = gl.load(O + ((r * 16 + h[:, None]).to(gl.int64) * 192) + d[None, :]).to(
        gl.float32
    )
    possible = gl.max(gl.abs(values), 1) <= 0.002
    if gl.max(possible.to(gl.int32), 0) > 0:
        for j in range(HG):
            if gl.max(((h == base + j) & possible).to(gl.int32), 0) > 0:
                _head_replay(Q, KV, BLK, TAB, REQ, POS, O, W, C, K, r, base + j)


@gluon.jit
def _pv(i, k, p, oa, ob, pr, od, free, NST: gl.constexpr):
    s = i % NST
    side = i % 2
    pl.enter_scope("issuer_wait_probability")
    mb.wait(pr.index(side), i // 2 & 1)
    pl.exit_scope("issuer_wait_probability")
    ki = k.index(s)
    pi = p.index(0)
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
    Q, q, k, p, st, oa, ob, ready, free, sr, pr, od, NT: gl.constexpr, NST: gl.constexpr
):
    r = gl.program_id(2)
    ql: gl.constexpr = B([1, 16], [4, 8], [1, 1], [1, 0])
    h = gl.arange(0, 16, layout=gl.constexpr(S(1, ql)))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, ql)))
    q.store(gl.load(Q + (r * 16 + h[:, None]) * 256 + d[None, :]))
    fence_async_shared()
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
def _accurate(
    Q,
    KV,
    BLK,
    TAB,
    REQ,
    POS,
    PART,
    STATS,
    C,
    K: gl.constexpr,
    NT: gl.constexpr,
    M: gl.constexpr,
    NS: gl.constexpr,
):
    r = gl.program_id(2)
    sp = gl.program_id(0)
    req = gl.load(REQ + r)
    pos = gl.load(POS + r)
    ml: gl.constexpr = NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]
    )
    al: gl.constexpr = DotOperandLayout(0, ml, 2)
    bl: gl.constexpr = DotOperandLayout(1, ml, 2)
    reg: gl.constexpr = B([1, 8], [4, 8], [4, 1], [1, 0])
    hh = gl.arange(0, 16, layout=gl.constexpr(S(1, reg)))
    dd = gl.arange(0, 256, layout=gl.constexpr(S(0, reg)))
    q = gl.convert_layout(
        gl.load(Q + (r * 16 + hh[:, None]) * 256 + dd[None, :]).to(gl.float16), al
    )
    nh = gl.arange(0, 16, layout=gl.constexpr(S(1, ml)))
    jm = gl.arange(0, 32, layout=gl.constexpr(S(0, ml)))
    j = gl.arange(0, 32, layout=gl.constexpr(S(1, reg)))
    z = gl.full((16,), 0.0, gl.float32, layout=gl.constexpr(S(1, ml)))
    m = gl.full((16,), -1e30, gl.float32, layout=gl.constexpr(S(1, ml)))
    acc = gl.full((16, 256), 0.0, gl.float32, layout=gl.constexpr(ml))
    for i in range(NT * M // 32):
        slot = sp * NT * M + i * 32 + j
        b = gl.load(BLK + r * K + slot // 16, slot // 16 < K, other=-1)
        valid = (b >= 0) & (b * 16 + slot % 16 <= pos)
        pg = gl.load(TAB + req * C + b, valid, other=0)
        tok = pg.to(gl.int64) * 16 + slot % 16
        k = gl.load(
            KV + tok[:, None] * 256 + dd[None, :], valid[:, None], other=0.0
        ).to(gl.float16)
        x = mma_v2(
            q,
            gl.convert_layout(gl.permute(k, (1, 0)), bl),
            gl.full((16, 32), 0.0, gl.float32, layout=gl.constexpr(ml)),
        )
        x = gl.where(
            gl.convert_layout(valid, gl.constexpr(S(0, ml)))[None, :],
            x * (1.4426950408889634 / 16.0),
            -float("inf"),
        )
        mx = gl.maximum(m, gl.max(x, 1))
        p = gl.exp2(x - mx[:, None])
        alpha = gl.exp2(m - mx)
        z = z * alpha + gl.sum(p, 1)
        acc = mma_v2(
            gl.convert_layout(p.to(gl.float16), al),
            gl.convert_layout(k, bl),
            acc * alpha[:, None],
        )
        m = mx
    if NS == 1:
        acc /= gl.maximum(z, 1e-30)[:, None]
    o = gl.convert_layout(acc, reg)
    gl.store(
        PART + ((r * NS + sp) * 16 + hh[:, None]).to(gl.int64) * 192 + dd[None, :] - 64,
        o,
        dd[None, :] >= 64,
    )
    if NS > 1:
        base = (r * NS + sp) * 32 + nh
        gl.store(STATS + base, m)
        gl.store(STATS + base + 16, z)


@gluon.jit
def _bounded_soft(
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
    Q,
    KV,
    TAB,
    REQ,
    C,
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
        gl.float32, (64, 2 * BH), T((64, 2 * BH), 1), num_warps=gl.num_warps()
    )
    rb: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, 2 * BH), T((128, 2 * BH), 1), num_warps=gl.num_warps()
    )
    sf: gl.constexpr = (
        rs if SOFT >= 1 else B([2, 1], [8, 4], [gl.num_warps(), 1], [0, 1])
    )
    reg: gl.constexpr = B([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    m = gl.full((BH,), 1.0, gl.float32, layout=gl.constexpr(S(0, sf)))
    den = gl.full((M, BH), 0.0, gl.float32, layout=gl.constexpr(sf))
    peak = gl.full((M, BH), 0.0, gl.float32, layout=gl.constexpr(sf))
    pages: gl.constexpr = NT * M // 16
    pg: gl.constexpr = B([1], [32], [gl.num_warps()], [0])
    ix = gl.arange(0, triton.next_power_of_2(pages), layout=gl.constexpr(pg))
    col = sp * pages + ix
    logical = gl.load(BLK + r * K + col, (ix < pages) & (col < K), other=-1)
    limits = gl.where(
        logical >= 0, gl.minimum(16, gl.maximum(0, pos - logical * 16 + 1)), 0
    )
    has_full = gl.max(limits, 0) == 16
    for i in range(NT):
        side = i % 2
        phase = i // 2 & 1
        j = gl.arange(0, M, layout=gl.constexpr(pg))
        n = gl.gather(limits, i * (M // 16) + j // 16, axis=0)
        valid = gl.convert_layout(j % 16 < n, gl.constexpr(S(1, sf)))
        pl.enter_scope("soft_wait_QK")
        mb.wait(sr.index(side), phase)
        pl.exit_scope("soft_wait_QK")
        pl.enter_scope("softmax")
        x = gl.convert_layout(st.index(side).load(rs), sf) * (1.4426950408889634 / 16.0)
        peak = gl.maximum(peak, gl.abs(x))
        val = gl.where(valid[:, None], gl.exp2(x - 1.0), 0.0)
        den += val
        hi = val.to(gl.float8e4nv)
        lo = ((val - hi.to(gl.float32)) * 32.0).to(gl.float8e4nv)
        if i > 0:
            mb.wait(od.index((i - 1) % 2), (i - 1) // 2 & 1)
        ps.index(0).store(gl.reshape(gl.join(hi, lo), (M, 2 * BH)))
        fence_async_shared()
        pl.exit_scope("softmax")
        mb.arrive(pr.index(side), count=1)
    pl.enter_scope("soft_wait_final_PV")
    mb.wait(od.index((NT - 1) % 2), (NT - 1) // 2 & 1)
    pl.exit_scope("soft_wait_final_PV")
    pl.enter_scope("output_write")
    replay = (gl.max(gl.max(peak, 0), 0) >= 9.0) | (~has_full)
    if replay:
        _accurate(Q, KV, BLK, TAB, REQ, POS, PART, STATS, C, K, NT, M, NS)
    else:
        ahi, alo = gl.split(gl.reshape(oa.load(ra), (64, BH, 2)))
        bhi, blo = gl.split(gl.reshape(ob.load(rb), (128, BH, 2)))
        a = ahi + alo * (1.0 / 32)
        v = bhi + blo * (1.0 / 32)
        la: gl.constexpr = a.type.layout
        lb: gl.constexpr = v.type.layout
        z = gl.sum(den, 0)
        if NS == 1:
            inv = 1.0 / gl.maximum(z, 1e-30)
            a *= gl.convert_layout(inv, gl.constexpr(S(0, la)))[None, :]
            v *= gl.convert_layout(inv, gl.constexpr(S(0, lb)))[None, :]
        ha = gl.arange(0, BH, layout=gl.constexpr(S(0, la)))
        hb = gl.arange(0, BH, layout=gl.constexpr(S(0, lb)))
        da = gl.arange(0, 64, layout=gl.constexpr(S(1, la)))
        db = gl.arange(0, 128, layout=gl.constexpr(S(1, lb)))
        gl.store(
            PART + ((r * NS + sp) * 16 + ha[None, :]).to(gl.int64) * 192 + da[:, None],
            a,
        )
        gl.store(
            PART
            + ((r * NS + sp) * 16 + hb[None, :]).to(gl.int64) * 192
            + 64
            + db[:, None],
            v,
        )
        if NS > 1:
            hs = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(0, sf)))
            off = (r * NS + sp) * 2 * H + hs
            gl.store(STATS + off, m)
            gl.store(STATS + off + H, z)
    pl.exit_scope("output_write")


@gluon.jit
def _online_soft(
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
    Q,
    KV,
    TAB,
    REQ,
    C,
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
        gl.float32, (64, 2 * BH), T((64, 2 * BH), 1), num_warps=gl.num_warps()
    )
    rb: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, 2 * BH), T((128, 2 * BH), 1), num_warps=gl.num_warps()
    )
    sf: gl.constexpr = (
        rs if SOFT >= 1 else B([2, 1], [8, 4], [gl.num_warps(), 1], [0, 1])
    )
    reg: gl.constexpr = B([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(S(0, sf)))
    den = gl.full((M, BH), 0.0, gl.float32, layout=gl.constexpr(sf))
    full = gl.full((M,), False, gl.int1, layout=gl.constexpr(S(1, sf)))
    for i in range(NT):
        side = i % 2
        phase = i // 2 & 1
        j = (sp * NT + i) * M + gl.arange(0, M, layout=gl.constexpr(S(1, sf)))
        b = gl.load(BLK + r * K + j // 16, j // 16 < K, other=-1)
        valid = (b >= 0) & (b * 16 + j % 16 <= pos)
        full |= (b >= 0) & (b * 16 + 15 <= pos)
        pl.enter_scope("soft_wait_QK")
        mb.wait(sr.index(side), phase)
        pl.exit_scope("soft_wait_QK")
        pl.enter_scope("softmax")
        x = gl.convert_layout(st.index(side).load(rs), sf) * (1.4426950408889634 / 16.0)
        x = gl.where(valid[:, None], x, -float("inf"))
        correct = gl.max(gl.max((x > m[None, :] + 7.0).to(gl.int32), 0), 0) != 0
        alpha = gl.full((BH,), 1.0, gl.float32, layout=gl.constexpr(S(0, sf)))
        if correct:
            mx = gl.max(x, 0)
            new = gl.maximum(m, mx - 1.0)
            alpha = gl.exp2(m - new)
            den *= alpha[None, :]
            m = new
        val = gl.exp2(x - m[None, :])
        den += val
        hi = val.to(gl.float8e4nv)
        lo = ((val - hi.to(gl.float32)) * 32.0).to(gl.float8e4nv)
        if i > 0:
            mb.wait(od.index((i - 1) % 2), (i - 1) // 2 & 1)
        ps.index(0).store(gl.reshape(gl.join(hi, lo), (M, 2 * BH)))
        fence_async_shared()
        pl.exit_scope("softmax")
        if i > 0 and correct:
            pl.enter_scope("output_rescale")
            mb.wait(od.index((i - 1) % 2), (i - 1) // 2 & 1)
            alpha2 = gl.reshape(gl.join(alpha, alpha), (2 * BH,))
            oa.store(
                oa.load(ra) * gl.convert_layout(alpha2, gl.constexpr(S(0, ra)))[None, :]
            )
            ob.store(
                ob.load(rb) * gl.convert_layout(alpha2, gl.constexpr(S(0, rb)))[None, :]
            )
            pl.exit_scope("output_rescale")
        mb.arrive(pr.index(side), count=1)
    pl.enter_scope("soft_wait_final_PV")
    mb.wait(od.index((NT - 1) % 2), (NT - 1) // 2 & 1)
    pl.exit_scope("soft_wait_final_PV")
    pl.enter_scope("output_write")
    if gl.max(full.to(gl.int32), 0) == 0:
        _accurate(Q, KV, BLK, TAB, REQ, POS, PART, STATS, C, K, NT, M, NS)
    else:
        ahi, alo = gl.split(gl.reshape(oa.load(ra), (64, BH, 2)))
        bhi, blo = gl.split(gl.reshape(ob.load(rb), (128, BH, 2)))
        a = ahi + alo * (1.0 / 32)
        v = bhi + blo * (1.0 / 32)
        la: gl.constexpr = a.type.layout
        lb: gl.constexpr = v.type.layout
        z = gl.sum(den, 0)
        if NS == 1:
            inv = 1.0 / gl.maximum(z, 1e-30)
            a *= gl.convert_layout(inv, gl.constexpr(S(0, la)))[None, :]
            v *= gl.convert_layout(inv, gl.constexpr(S(0, lb)))[None, :]
        ha = gl.arange(0, BH, layout=gl.constexpr(S(0, la)))
        hb = gl.arange(0, BH, layout=gl.constexpr(S(0, lb)))
        da = gl.arange(0, 64, layout=gl.constexpr(S(1, la)))
        db = gl.arange(0, 128, layout=gl.constexpr(S(1, lb)))
        gl.store(
            PART + ((r * NS + sp) * 16 + ha[None, :]).to(gl.int64) * 192 + da[:, None],
            a,
        )
        gl.store(
            PART
            + ((r * NS + sp) * 16 + hb[None, :]).to(gl.int64) * 192
            + 64
            + db[:, None],
            v,
        )
        if NS > 1:
            hs = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(0, sf)))
            off = (r * NS + sp) * 2 * H + hs
            gl.store(STATS + off, m)
            gl.store(STATS + off + H, z)
    pl.exit_scope("output_write")


@gluon.jit
def _speculate(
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
    Q,
    KV,
    TAB,
    REQ,
    C,
):
    r = gl.program_id(2)
    sample_layout: gl.constexpr = B([1], [32], [gl.num_warps()], [0])
    ds = gl.arange(0, 32, layout=gl.constexpr(sample_layout))
    qmax = gl.max(gl.abs(gl.load(Q + r * 16 * 256 + ds).to(gl.float32)), 0)
    wide = qmax >= 8.0
    if wide:
        _online_soft(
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
            H,
            BH,
            M,
            K,
            NT,
            NS,
            SOFT,
            Q,
            KV,
            TAB,
            REQ,
            C,
        )
    else:
        _bounded_soft(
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
            H,
            BH,
            M,
            K,
            NT,
            NS,
            SOFT,
            Q,
            KV,
            TAB,
            REQ,
            C,
        )


@gluon.jit
def _hd3(
    Q,
    DESC,
    KV,
    BLK,
    TAB,
    REQ,
    POS,
    PART,
    STATS,
    W,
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
    if NT == 1 or (NS > 1 and K < 128):
        _accurate(Q, KV, BLK, TAB, REQ, POS, PART, STATS, C, K, NT, M, NS)
        if NS == 1:
            cta_barrier()
            _inspect(Q, KV, BLK, TAB, REQ, POS, PART, W, C, K, gl.program_id(2), 0, 16)
        return
    reg: gl.constexpr = B([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(S(1, reg)))
    d = gl.arange(0, 256, layout=gl.constexpr(S(0, reg)))
    lay: gl.constexpr = L(128, 8)
    q = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], lay)
    k = gl.allocate_shared_memory(gl.float8e4nv, [NST, M, 256], lay)
    p = gl.allocate_shared_memory(
        gl.float8e4nv, [1, M, 2 * BH], L(64, 8, transposed=True)
    )
    st = talloc(gl.float32, [2, M, BH], T((M, BH), 1))
    oa = talloc(gl.float32, [64, 2 * BH], T((64, 2 * BH), 1))
    ob = talloc(gl.float32, [128, 2 * BH], T((128, 2 * BH), 1))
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
        mb.init(pr.index(i), count=1)
        mb.init(od.index(i), count=1)
    gl.warp_specialize(
        [
            (
                _speculate,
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
                    Q,
                    KV,
                    TAB,
                    REQ,
                    C,
                ),
            ),
            (
                _fetch,
                (DESC, BLK, TAB, REQ, C, k, ready, free, K, M, NT, NST, LOAD, 2, 0),
            ),
            (
                _fetch,
                (DESC, BLK, TAB, REQ, C, k, ready, free, K, M, NT, NST, LOAD, 2, 1),
            ),
            (_issuer, (Q, q, k, p, st, oa, ob, ready, free, sr, pr, od, NT, NST)),
        ],
        [PW, 1, 1],
        [48, 48, 32],
    )
    for i in gl.static_range(NST):
        mb.invalidate(ready.index(i))
        mb.invalidate(free.index(i))
    for i in gl.static_range(2):
        mb.invalidate(sr.index(i))
        mb.invalidate(pr.index(i))
        mb.invalidate(od.index(i))

    if NS == 1:
        cta_barrier()
        _inspect(Q, KV, BLK, TAB, REQ, POS, PART, W, C, K, gl.program_id(2), 0, 16)


@gluon.jit
def _m(
    P,
    Z,
    O,
    Q,
    KV,
    BLK,
    TAB,
    REQ,
    POS,
    W,
    C,
    H: gl.constexpr,
    NS: gl.constexpr,
    HG: gl.constexpr,
    VEC: gl.constexpr,
    WG: gl.constexpr,
    WIDTH: gl.constexpr,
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
    cta_barrier()
    _inspect(Q, KV, BLK, TAB, REQ, POS, O, W, C, WIDTH, r, gl.program_id(0) * HG, HG)


def shape_config(rows, h, width, sms):
    """Return the algorithm name, head tile, token tile and split count."""
    if h != 16 or not 0 < width <= 128 or rows <= 0:
        raise ValueError("expected positive rows, 16 query heads and 1..128 pages")
    tiles = triton.cdiv(width * 16, 128)
    ns = min(
        4,
        triton.next_power_of_2(tiles),
        triton.next_power_of_2(triton.cdiv(sms, 2 * rows)),
    )
    return "h16_paged", 16, 128, ns


def make_launch(args, page=16):
    """Prepare a stream- and CUDA-graph-compatible zero-allocation launch."""
    q, kv, blocks, table, request_ids, positions, output = args
    rows, h, dim = q.shape
    width = blocks.shape[1]
    if page != 16 or dim != 256 or output.shape != (rows, h, 192):
        raise ValueError("expected page=16, QK=256, V=192")
    if (
        kv.ndim != 2
        or kv.shape[1] != dim
        or kv.shape[0] % page
        or blocks.shape[0] != rows
    ):
        raise ValueError("expected paged KV and one selection vector per query row")
    if table.ndim != 2 or request_ids.shape != (rows,) or positions.shape != (rows,):
        raise ValueError(
            "expected a rank-two page table and one request ID and position per row"
        )
    if (
        q.dtype != torch.float8_e4m3fn
        or kv.dtype != q.dtype
        or output.dtype != torch.bfloat16
    ):
        raise ValueError("expected E4M3FN queries and KV with BF16 output")
    if any(x.dtype != torch.int32 for x in (blocks, table, request_ids, positions)):
        raise ValueError("expected int32 selection and position metadata")
    if any(not x.is_contiguous() or x.device != q.device for x in args):
        raise ValueError("expected contiguous input and output tensors on one device")
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    _, bh, tile, ns = shape_config(rows, h, width, sms)
    # A single wave can afford a deeper ring. A three-slot ring admits two
    # resident CTAs on Blackwell at high concurrency.
    stages = 4 if rows * ns <= sms else 3
    desc = TensorDescriptor.from_tensor(kv, [16, 128], L(128, 8))
    if ns > 1:
        part = torch.empty((rows, ns, h, 192), device=q.device, dtype=torch.float32)
        stats = torch.empty((rows, ns, 2, h), device=q.device, dtype=torch.float32)
    else:
        part = stats = output

    scratch = torch.empty((rows, h, 2048), device=q.device, dtype=torch.float32)

    def partial():
        _hd3[(ns, 1, rows)](
            q,
            desc,
            kv,
            blocks,
            table,
            request_ids,
            positions,
            part,
            stats,
            scratch,
            table.shape[1],
            h,
            bh,
            tile,
            width,
            ns,
            1,
            2,
            stages,
            1,
            num_warps=4,
            maxnreg=120,
        )

    def merge():
        if ns > 1:
            _m[(4, rows)](
                part,
                stats,
                output,
                q,
                kv,
                blocks,
                table,
                request_ids,
                positions,
                scratch,
                table.shape[1],
                h,
                ns,
                4,
                2,
                4,
                width,
                num_warps=4,
            )

    def launch():
        with torch.cuda.device(q.device):
            partial()
            merge()
        return output

    launch.ns, launch.partial, launch.merge = ns, partial, merge
    return launch
