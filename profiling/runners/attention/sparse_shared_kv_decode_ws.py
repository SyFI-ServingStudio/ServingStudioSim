"""Pipelined heads-outer split attention, for 64/128 head tiles on SM10x.

Three roles: fetch the paged tile, issue QK(next)/PV(previous), compute
softmax and rescale output. Reads of the PV accumulator occur only on an
actual max correction and at the end of a split. A valid row is never
assumed to share selection IDs with its neighbors.
"""

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    NVMMASharedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier

from .sparse_shared_kv_decode import get_tmem_reg_layout


@gluon.jit
def _producer(
    DESC,
    B,
    TAB,
    REQ,
    C,
    ks,
    ready,
    free,
    K: gl.constexpr,
    BN: gl.constexpr,
    ST: gl.constexpr,
    S: gl.constexpr,
    NT: gl.constexpr,
    BULK: gl.constexpr,
):
    row, split = gl.program_id(2), gl.program_id(0)
    req = gl.load(REQ + row)
    for i in range(NT):
        slot = i % ST
        phase = (i // ST) & 1
        tile = split + i * S
        mbarrier.wait(free.index(slot), phase ^ 1)
        sm = ks.index(slot)
        bar = ready.index(slot)
        mbarrier.expect(bar, BN * 256)
        if BULK:
            for p in gl.static_range(BN // 16):
                offset = tile * (BN // 16) + p
                b = gl.load(B + row * K + offset, offset < K, other=-1)
                page = gl.load(TAB + req * C + b, b >= 0, other=-1)
                for d in gl.static_range(2):
                    tma.async_copy_global_to_shared(
                        DESC,
                        [page * 16, d * 128],
                        bar,
                        sm.slice(d * 128, 128, dim=1).slice(p * 16, 16, dim=0),
                    )
        else:
            ix: gl.constexpr = SliceLayout(0, BlockedLayout([1, 4], [32, 1], [1, 1], [1, 0]))
            j = tile * BN + gl.arange(0, BN, layout=gl.constexpr(ix))
            b = gl.load(B + row * K + j // 16, j < K * 16, other=-1)
            page = gl.load(TAB + req * C + b, b >= 0, other=-1)
            tma.async_gather(DESC, page * 16 + j % 16, 0, bar, sm)


@gluon.jit
def _pv(i, ks, ps, oo, pr, od, free, ST: gl.constexpr):
    s = i % ST
    side = i % 2
    mbarrier.wait(pr.index(side), (i // 2) & 1)
    tcgen05_mma(
        ps.index(side), ks.index(s), oo, use_acc=i != 0, mbarriers=[od.index(side), free.index(s)]
    )


@gluon.jit
def _issue(qt, ks, ps, ss, oo, ready, free, sr, pr, od, NT: gl.constexpr, ST: gl.constexpr):
    for i in range(NT):
        s = i % ST
        mbarrier.wait(ready.index(s), (i // ST) & 1)
        tcgen05_mma(
            qt,
            ks.index(s).permute((1, 0)),
            ss.index(i % 2),
            use_acc=False,
            mbarriers=[sr.index(i % 2)],
        )
        if i > 0:
            _pv(i - 1, ks, ps, oo, pr, od, free, ST)
    _pv(NT - 1, ks, ps, oo, pr, od, free, ST)


@gluon.jit
def _soft(
    B,
    POS,
    PART,
    LSE,
    ROWS,
    ps,
    ss,
    oo,
    sr,
    pr,
    od,
    H: gl.constexpr,
    BH: gl.constexpr,
    BN: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    NT: gl.constexpr,
    NATIVE: gl.constexpr,
):
    row = gl.program_id(2)
    split = gl.program_id(0)
    hg = gl.program_id(1)
    pos = gl.load(POS + row)
    rs: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (BH, BN), TensorMemoryLayout((BH, BN), 1), num_warps=gl.num_warps()
    )
    ro: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (BH, 256), TensorMemoryLayout((BH, 256), 1), num_warps=gl.num_warps()
    )
    if NATIVE:
        soft: gl.constexpr = rs
    else:
        soft: gl.constexpr = BlockedLayout([1, 2], [4, 8], [gl.num_warps(), 1], [1, 0])
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(1, soft)))
    den = gl.full((BH,), 0, gl.float32, layout=gl.constexpr(SliceLayout(1, soft)))
    for i in range(NT):
        tile = split + i * S
        side = i % 2
        phase = (i // 2) & 1
        j = tile * BN + gl.arange(0, BN, layout=gl.constexpr(SliceLayout(0, soft)))
        b = gl.load(B + row * K + j // 16, j < K * 16, other=-1)
        good = (b >= 0) & (b * 16 + j % 16 <= pos)
        mbarrier.wait(sr.index(side), phase)
        scores = gl.convert_layout(ss.index(side).load(rs), soft) * (1.4426950408889634 / 16.0)
        scores = gl.where(good[None, :], scores, -float("inf"))
        top = gl.maximum(m, gl.max(scores, 1))
        correct = gl.max((top > m + 4.0).to(gl.int32), 0) != 0
        new = gl.where(correct, top, m)
        alpha = gl.exp2(m - new)
        m = new
        p = gl.exp2(scores - m[:, None])
        den = den * alpha + gl.sum(p, 1)
        ps.index(side).store(p.to(gl.float8e4nv))
        fence_async_shared()
        if i > 0 and correct:
            mbarrier.wait(od.index((i - 1) % 2), ((i - 1) // 2) & 1)
            oo.store(
                oo.load(ro) * gl.convert_layout(alpha, gl.constexpr(SliceLayout(1, ro)))[:, None]
            )
        mbarrier.arrive(pr.index(side), count=1)
    mbarrier.wait(od.index((NT - 1) % 2), ((NT - 1) // 2) & 1)
    z = (
        oo.load(ro)
        / gl.convert_layout(gl.maximum(den, 1e-30), gl.constexpr(SliceLayout(1, ro)))[:, None]
    )
    g: gl.constexpr = BlockedLayout([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, g)))
    d = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, g)))
    gl.store(
        PART + ((split * ROWS + row) * H + h[:, None]) * 192 + d[None, :] - 64,
        gl.convert_layout(z, g),
        d[None, :] >= 64,
    )
    if S > 1:
        gl.store(
            LSE + (split * ROWS + row) * H + h,
            gl.convert_layout(
                gl.where(den > 0, m + gl.log2(den), -1e30), gl.constexpr(SliceLayout(1, g))
            ),
        )


@gluon.jit
def _ws(
    Q,
    DESC,
    B,
    TAB,
    REQ,
    POS,
    PART,
    LSE,
    C,
    ROWS,
    H: gl.constexpr,
    BH: gl.constexpr,
    BN: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    BULK: gl.constexpr,
    NATIVE: gl.constexpr,
    ST: gl.constexpr,
):
    NT: gl.constexpr = triton.cdiv(triton.cdiv(K * 16, BN), S)
    g: gl.constexpr = BlockedLayout([1, 16], [4, 8], [gl.num_warps(), 1], [1, 0])
    h = gl.program_id(1) * BH + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, g)))
    d = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, g)))
    qt = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], DESC.layout)
    qt.store(gl.load(Q + ((gl.program_id(2) * H + h[:, None]) * 256 + d[None, :])))
    fence_async_shared()
    ks = gl.allocate_shared_memory(gl.float8e4nv, [ST, BN, 256], DESC.layout)
    ps = gl.allocate_shared_memory(
        gl.float8e4nv, [2, BH, BN], NVMMASharedLayout.get_default_for([BH, BN], gl.float8e4nv)
    )
    ss = allocate_tensor_memory(gl.float32, [2, BH, BN], TensorMemoryLayout((BH, BN), 1))
    oo = allocate_tensor_memory(gl.float32, [BH, 256], TensorMemoryLayout((BH, 256), 1))
    ready = gl.allocate_shared_memory(gl.int64, [ST, 1], mbarrier.MBarrierLayout())
    free = gl.allocate_shared_memory(gl.int64, [ST, 1], mbarrier.MBarrierLayout())
    sr = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    pr = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    od = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(ST):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(free.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(sr.index(i), count=1)
        mbarrier.init(pr.index(i), count=1)
        mbarrier.init(od.index(i), count=1)
    gl.warp_specialize(
        [
            (_soft, (B, POS, PART, LSE, ROWS, ps, ss, oo, sr, pr, od, H, BH, BN, K, S, NT, NATIVE)),
            (_producer, (DESC, B, TAB, REQ, C, ks, ready, free, K, BN, ST, S, NT, BULK)),
            (_issue, (qt, ks, ps, ss, oo, ready, free, sr, pr, od, NT, ST)),
        ],
        [1, 1],
        [32, 32],
    )
    for i in gl.static_range(ST):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(free.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(sr.index(i))
        mbarrier.invalidate(pr.index(i))
        mbarrier.invalidate(od.index(i))
