"""SM100 sparse-prefill experiment: TMA gather -> native FP8 UMMA -> TMEM softmax.

Dataflow port of FlashMLA's SM100 row-outer sparse prefill (15f13e5 head128):
heads form M and selected tokens form N. The source is BF16 and specialized to
576/512; here both the score and PV UMMA consume FP8, from one paged 256-byte
vector. Compile for the current GPU; no precompiled CUDA binaries.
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
def _prefill(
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
    V: gl.constexpr,
    K: gl.constexpr,
    PAGE: gl.constexpr,
    BH: gl.constexpr,
    BN: gl.constexpr,
):
    row, group = gl.program_id(0), gl.program_id(1)
    g: gl.constexpr = BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    idx_layout: gl.constexpr = SliceLayout(0, BlockedLayout([1, 4], [32, 1], [1, 4], [1, 0]))
    soft: gl.constexpr = BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
    kl: gl.constexpr = DESC.layout
    qt = gl.allocate_shared_memory(gl.float8e4nv, [BH, D], kl)
    kt = gl.allocate_shared_memory(gl.float8e4nv, [BN, D], kl)
    ps = gl.allocate_shared_memory(
        gl.float8e4nv, [BH, BN], NVMMASharedLayout.get_default_for([BH, BN], gl.float8e4nv)
    )
    ts_layout: gl.constexpr = TensorMemoryLayout((BH, BN), col_stride=1)
    to_layout: gl.constexpr = TensorMemoryLayout((BH, 256), col_stride=1)
    ts = allocate_tensor_memory(gl.float32, [BH, BN], ts_layout)
    to = allocate_tensor_memory(gl.float32, [BH, 256], to_layout)
    rs: gl.constexpr = get_tmem_reg_layout(gl.float32, (BH, BN), ts_layout, num_warps=4)
    ro: gl.constexpr = get_tmem_reg_layout(gl.float32, (BH, 256), to_layout, num_warps=4)
    h = group * BH + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, g)))
    d = gl.arange(0, D, layout=gl.constexpr(SliceLayout(0, g)))
    q = gl.load(Q + ((row * H + h[:, None]) * D + d[None, :]), h[:, None] < H, other=0.0)
    qt.store(q)
    fence_async_shared()
    loadbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(loadbar, count=1)
    mmabar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(mmabar, count=1)
    mask = gl.arange(0, BN, layout=gl.constexpr(idx_layout))
    pos = gl.load(POS + row)
    req = gl.load(REQ + row)
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(1, soft)))
    denom = gl.full((BH,), 0, gl.float32, layout=gl.constexpr(SliceLayout(1, soft)))
    acc = gl.full((BH, D), 0, gl.float32, layout=gl.constexpr(ro))
    for i in range(triton.cdiv(K * PAGE, BN)):
        j = i * BN + mask
        block = gl.load(BLOCK + row * K + j // PAGE, j < K * PAGE, other=-1)
        valid = (block >= 0) & (block * PAGE + j % PAGE <= pos)
        phy = gl.load(TABLE + req * C + block, valid, other=0) * PAGE + j % PAGE
        mbarrier.expect(loadbar, BN * D)
        tma.async_gather(DESC, phy, 0, loadbar, kt)
        mbarrier.wait(loadbar, i & 1)
        tcgen05_mma(qt, kt.permute((1, 0)), ts, use_acc=False, mbarriers=[mmabar])
        mbarrier.wait(mmabar, 0)
        scores = gl.convert_layout(ts.load(rs), soft) * (1.4426950408889634 / 16.0)
        good = gl.convert_layout(valid, gl.constexpr(SliceLayout(0, soft)))
        scores = gl.where(good[None, :], scores, -float("inf"))
        new = gl.maximum(m, gl.max(scores, 1))
        alpha = gl.exp2(m - new)
        p = gl.exp2(scores - new[:, None])
        m = new
        denom = denom * alpha + gl.sum(p, 1)
        ps.store(p.to(gl.float8e4nv))
        fence_async_shared()
        to.store(acc * gl.convert_layout(alpha, gl.constexpr(SliceLayout(1, ro)))[:, None])
        tcgen05_mma(ps, kt, to, mbarriers=[mmabar])
        mbarrier.wait(mmabar, 1)
        acc = to.load(ro)
    mbarrier.invalidate(loadbar)
    mbarrier.invalidate(mmabar)
    o = gl.convert_layout(
        acc
        / gl.convert_layout(gl.maximum(denom, 1e-30), gl.constexpr(SliceLayout(1, ro)))[:, None],
        g,
    )
    gl.store(
        OUT + (row * H + h[:, None]) * V + d[None, :] - (D - V),
        o,
        (h[:, None] < H) & (d[None, :] >= D - V),
    )


def make_launch(args, page, *, bh=64, bn=128):
    q, kv, blocks, table, req, pos, out = args
    rows, h, d = q.shape
    desc = TensorDescriptor.from_tensor(kv, [1, d], NVMMASharedLayout(128, 8))

    def launch():
        _prefill[(rows, triton.cdiv(h, bh))](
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
            out.shape[-1],
            blocks.shape[1],
            page,
            bh,
            bn,
            num_warps=4,
        )
        return out

    return launch
