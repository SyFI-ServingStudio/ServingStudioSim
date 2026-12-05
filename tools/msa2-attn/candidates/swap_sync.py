"""Blackwell MQA: K @ Q.T with 128 selected tokens on M and real heads on N;
V.T @ P.T uses 64+128 nonrotary value lanes on M. No head padding on TP8.
See DeepGEMM SM100 paged MQA logits (09e7d8e) for swapAB and FlashMLA SM100
sparse prefill (15f13e5) for TMA gather/online attention with shared K/V.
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
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from profiling.runners.attention.sparse_shared_kv_layout import get_tmem_reg_layout


@gluon.jit
def _swap(
    Q,
    DESC,
    BLOCK,
    TABLE,
    REQ,
    POS,
    OUT,
    C,
    H: gl.constexpr,
    D: gl.constexpr,
    K: gl.constexpr,
    PAGE: gl.constexpr,
    BN: gl.constexpr,
    SPEC: gl.constexpr,
):
    row = gl.program_id(0)
    g: gl.constexpr = BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    ag: gl.constexpr = SliceLayout(0, BlockedLayout([1, 4], [32, 1], [1, 4], [1, 0]))
    soft: gl.constexpr = BlockedLayout([2, 1], [8, 4], [4, 1], [0, 1])
    qt = gl.allocate_shared_memory(gl.float8e4nv, [H, D], DESC.layout)
    kt = gl.allocate_shared_memory(gl.float8e4nv, [BN, D], DESC.layout)
    pt = gl.allocate_shared_memory(
        gl.float8e4nv, [BN, H], NVMMASharedLayout(64, 8, transposed=True)
    )
    ls: gl.constexpr = TensorMemoryLayout((BN, H), col_stride=1)
    la: gl.constexpr = TensorMemoryLayout((64, H), col_stride=1)
    lb: gl.constexpr = TensorMemoryLayout((128, H), col_stride=1)
    st = allocate_tensor_memory(gl.float32, [BN, H], ls)
    oa = allocate_tensor_memory(gl.float32, [64, H], la)
    ob = allocate_tensor_memory(gl.float32, [128, H], lb)
    rs: gl.constexpr = get_tmem_reg_layout(gl.float32, (BN, H), ls, num_warps=4)
    ra: gl.constexpr = get_tmem_reg_layout(gl.float32, (64, H), la, num_warps=4)
    rb: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, H), lb, num_warps=4)
    h = gl.arange(0, H, layout=gl.constexpr(SliceLayout(1, g)))
    d = gl.arange(0, D, layout=gl.constexpr(SliceLayout(0, g)))
    qt.store(gl.load(Q + (row * H + h[:, None]) * D + d[None, :]))
    fence_async_shared()
    loadbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(loadbar, count=1)
    mmabar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(mmabar, count=1)
    pos = gl.load(POS + row)
    req = gl.load(REQ + row)
    m = gl.full((H,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(0, soft)))
    denom = gl.full((H,), 0, gl.float32, layout=gl.constexpr(SliceLayout(0, soft)))
    oa.store(gl.full((64, H), 0, gl.float32, layout=gl.constexpr(ra)))
    ob.store(gl.full((128, H), 0, gl.float32, layout=gl.constexpr(rb)))
    for i in range(triton.cdiv(K * PAGE, BN)):
        j = i * BN + gl.arange(0, BN, layout=gl.constexpr(ag))
        block = gl.load(BLOCK + row * K + j // PAGE, j < K * PAGE, other=-1)
        valid = (block >= 0) & (block * PAGE + j % PAGE <= pos)
        phy = gl.load(TABLE + req * C + block, valid, other=0) * PAGE + j % PAGE
        mbarrier.expect(loadbar, BN * D)
        tma.async_gather(DESC, phy, 0, loadbar, kt)
        mbarrier.wait(loadbar, i & 1)
        tcgen05_mma(kt, qt.permute((1, 0)), st, use_acc=False, mbarriers=[mmabar])
        mbarrier.wait(mmabar, 0)
        scores = gl.convert_layout(st.load(rs), soft) * (1.4426950408889634 / 16.0)
        scores = gl.where(
            gl.convert_layout(valid, gl.constexpr(SliceLayout(1, soft)))[:, None],
            scores,
            -float("inf"),
        )
        new = gl.maximum(m, gl.max(scores, 0))
        if not SPEC or gl.max((new > m + 4.0).to(gl.int32), 0):
            alpha = gl.exp2(m - new)
            m = new
            denom *= alpha
            oa.store(
                oa.load(ra) * gl.convert_layout(alpha, gl.constexpr(SliceLayout(0, ra)))[None, :]
            )
            ob.store(
                ob.load(rb) * gl.convert_layout(alpha, gl.constexpr(SliceLayout(0, rb)))[None, :]
            )
        p = gl.exp2(scores - m[None, :])
        denom += gl.sum(p, 0)
        pt.store(p.to(gl.float8e4nv))
        fence_async_shared()
        tcgen05_mma(kt.slice(64, 64, dim=1).permute((1, 0)), pt, oa)
        tcgen05_mma(kt.slice(128, 128, dim=1).permute((1, 0)), pt, ob, mbarriers=[mmabar])
        mbarrier.wait(mmabar, 1)
    mbarrier.invalidate(loadbar)
    mbarrier.invalidate(mmabar)
    den = gl.maximum(denom, 1e-30)
    a = oa.load(ra) / gl.convert_layout(den, gl.constexpr(SliceLayout(0, ra)))[None, :]
    b = ob.load(rb) / gl.convert_layout(den, gl.constexpr(SliceLayout(0, rb)))[None, :]
    a = gl.convert_layout(gl.permute(a, (1, 0)), g)
    b = gl.convert_layout(gl.permute(b, (1, 0)), g)
    da = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, g)))
    db = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, g)))
    gl.store(OUT + (row * H + h[:, None]) * 192 + da[None, :], a)
    gl.store(OUT + (row * H + h[:, None]) * 192 + 64 + db[None, :], b)


def make_launch(args, page, *, spec=True):
    q, kv, blocks, table, req, pos, out = args
    rows, h, d = q.shape
    desc = TensorDescriptor.from_tensor(kv, [1, d], NVMMASharedLayout(64, 8))

    def launch():
        _swap[(rows,)](
            q,
            desc,
            blocks,
            table,
            req,
            pos,
            out,
            table.shape[1],
            h,
            d,
            blocks.shape[1],
            page,
            128,
            spec,
            num_warps=4,
        )
        return out

    return launch
