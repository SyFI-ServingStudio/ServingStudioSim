"""SM10x split-page FP8 attention. One CTA per (row, head tile, page split).

For a small local head count, keep tokens on UMMA's 64/128-wide M axis.
For wide MQA keep heads on M, and reuse the same shared KV tile for PV.
The launch boundary includes the weighted merge of the independent page splits.
"""

import torch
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

from .sparse_shared_kv_triton import _merge

# Triton 3.6 and 3.8 expose the same hardware register layout through
# different APIs (3.8 moved it onto the tensor-memory descriptor type).
try:
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:
    from triton.experimental.gluon.language.nvidia.blackwell import tensor_memory_descriptor_type

    @gluon.constexpr_function
    def get_tmem_reg_layout(dtype, shape, layout, num_warps):
        return tensor_memory_descriptor_type(dtype, shape, layout, shape).get_reg_layout(
            num_warps=num_warps
        )


@gluon.jit
def _load(
    DESC,
    BLOCK,
    TABLE,
    C,
    req,
    pos,
    row,
    tile,
    kt,
    bar,
    K: gl.constexpr,
    BN: gl.constexpr,
    BULK: gl.constexpr,
):
    ix: gl.constexpr = SliceLayout(0, BlockedLayout([1, 4], [32, 1], [1, 4], [1, 0]))
    j = tile * BN + gl.arange(0, BN, layout=gl.constexpr(ix))
    block = gl.load(BLOCK + row * K + j // 16, j < K * 16, other=-1)
    valid = (block >= 0) & (block * 16 + j % 16 <= pos)
    mbarrier.expect(bar, BN * 256)
    if BULK:
        for p in gl.static_range(BN // 16):
            b = gl.load(
                BLOCK + row * K + tile * (BN // 16) + p, tile * (BN // 16) + p < K, other=-1
            )
            page = gl.load(TABLE + req * C + b, b >= 0, other=0)
            tma.async_copy_global_to_shared(DESC, [page * 16, 0], bar, kt.slice(p * 16, 16, dim=0))
    else:
        phy = gl.load(TABLE + req * C + block, valid, other=0) * 16 + j % 16
        tma.async_gather(DESC, phy, 0, bar, kt)
    return valid


@gluon.jit
def _decode(
    Q,
    DESC,
    BLOCK,
    TABLE,
    REQ,
    POS,
    OUT,
    LSE,
    C,
    ROWS,
    H: gl.constexpr,
    BH: gl.constexpr,
    BN: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    BULK: gl.constexpr,
):
    split, hg, row = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    # Gathering consecutive splits on one row favors immutable Q and table reuse.
    g: gl.constexpr = BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    SWAP: gl.constexpr = BH < 64
    if SWAP:
        MX: gl.constexpr = BN
        NX: gl.constexpr = BH
        soft: gl.constexpr = BlockedLayout([2, 1], [8, 4], [4, 1], [0, 1])
        red: gl.constexpr = 0
    else:
        MX: gl.constexpr = BH
        NX: gl.constexpr = BN
        soft: gl.constexpr = BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
        red: gl.constexpr = 1
    ss: gl.constexpr = TensorMemoryLayout((MX, NX), col_stride=1)
    st = allocate_tensor_memory(gl.float32, [MX, NX], ss)
    rs: gl.constexpr = get_tmem_reg_layout(gl.float32, (MX, NX), ss, num_warps=4)
    qt = gl.allocate_shared_memory(gl.float8e4nv, [BH, 256], DESC.layout)
    kt = gl.allocate_shared_memory(gl.float8e4nv, [BN, 256], DESC.layout)
    if SWAP:
        ps = gl.allocate_shared_memory(
            gl.float8e4nv, [BN, BH], NVMMASharedLayout(64, 8, transposed=True)
        )
        la: gl.constexpr = TensorMemoryLayout((64, BH), col_stride=1)
        lb: gl.constexpr = TensorMemoryLayout((128, BH), col_stride=1)
        oa = allocate_tensor_memory(gl.float32, [64, BH], la)
        ob = allocate_tensor_memory(gl.float32, [128, BH], lb)
        ra: gl.constexpr = get_tmem_reg_layout(gl.float32, (64, BH), la, num_warps=4)
        rb: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, BH), lb, num_warps=4)
    else:
        ps = gl.allocate_shared_memory(
            gl.float8e4nv, [BH, BN], NVMMASharedLayout.get_default_for([BH, BN], gl.float8e4nv)
        )
        lo: gl.constexpr = TensorMemoryLayout((BH, 256), col_stride=1)
        oc = allocate_tensor_memory(gl.float32, [BH, 256], lo)
        rc: gl.constexpr = get_tmem_reg_layout(gl.float32, (BH, 256), lo, num_warps=4)
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, g)))
    d = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, g)))
    qt.store(gl.load(Q + ((row * H + h[:, None]) * 256 + d[None, :])))
    fence_async_shared()
    loadbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mmabar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(loadbar, count=1)
    mbarrier.init(mmabar, count=1)
    pos = gl.load(POS + row)
    req = gl.load(REQ + row)
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(red, soft)))
    denom = gl.full((BH,), 0, gl.float32, layout=gl.constexpr(SliceLayout(red, soft)))
    NT: gl.constexpr = triton.cdiv(triton.cdiv(K * 16, BN), S)
    for i in range(NT):
        tile = i * S + split
        valid = _load(DESC, BLOCK, TABLE, C, req, pos, row, tile, kt, loadbar, K, BN, BULK)
        mbarrier.wait(loadbar, i & 1)
        if SWAP:
            tcgen05_mma(kt, qt.permute((1, 0)), st, use_acc=False, mbarriers=[mmabar])
        else:
            tcgen05_mma(qt, kt.permute((1, 0)), st, use_acc=False, mbarriers=[mmabar])
        mbarrier.wait(mmabar, 0)
        scores = gl.convert_layout(st.load(rs), soft) * (1.4426950408889634 / 16.0)
        valid = gl.convert_layout(valid, gl.constexpr(SliceLayout(1 - red, soft)))
        if SWAP:
            scores = gl.where(valid[:, None], scores, -float("inf"))
        else:
            scores = gl.where(valid[None, :], scores, -float("inf"))
        new = gl.maximum(m, gl.max(scores, red))
        if i == 0:
            m = new
        elif gl.max((new > m + 4.0).to(gl.int32), 0):
            # Only read/write the PV accumulator when FP8 probability range needs it.
            alpha = gl.exp2(m - new)
            denom *= alpha
            if SWAP:
                oa.store(
                    oa.load(ra)
                    * gl.convert_layout(alpha, gl.constexpr(SliceLayout(0, ra)))[None, :]
                )
                ob.store(
                    ob.load(rb)
                    * gl.convert_layout(alpha, gl.constexpr(SliceLayout(0, rb)))[None, :]
                )
            else:
                oc.store(
                    oc.load(rc)
                    * gl.convert_layout(alpha, gl.constexpr(SliceLayout(1, rc)))[:, None]
                )
            m = new
        if SWAP:
            p = gl.exp2(scores - m[None, :])
        else:
            p = gl.exp2(scores - m[:, None])
        denom += gl.sum(p, red)
        ps.store(p.to(gl.float8e4nv))
        fence_async_shared()
        if SWAP:
            tcgen05_mma(kt.slice(64, 64, dim=1).permute((1, 0)), ps, oa, use_acc=i != 0)
            tcgen05_mma(
                kt.slice(128, 128, dim=1).permute((1, 0)),
                ps,
                ob,
                use_acc=i != 0,
                mbarriers=[mmabar],
            )
        else:
            tcgen05_mma(ps, kt, oc, use_acc=i != 0, mbarriers=[mmabar])
        mbarrier.wait(mmabar, 1)
    den = gl.maximum(denom, 1e-30)
    offset = ((split * ROWS + row) * H + h[:, None]) * 192
    if SWAP:
        a = oa.load(ra) / gl.convert_layout(den, gl.constexpr(SliceLayout(0, ra)))[None, :]
        b = ob.load(rb) / gl.convert_layout(den, gl.constexpr(SliceLayout(0, rb)))[None, :]
        a = gl.convert_layout(gl.permute(a, (1, 0)), g)
        b = gl.convert_layout(gl.permute(b, (1, 0)), g)
        da = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, g)))
        db = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, g)))
        gl.store(OUT + offset + da[None, :], a)
        gl.store(OUT + offset + 64 + db[None, :], b)
    else:
        acc = oc.load(rc) / gl.convert_layout(den, gl.constexpr(SliceLayout(1, rc)))[:, None]
        gl.store(OUT + offset + d[None, :] - 64, gl.convert_layout(acc, g), d[None, :] >= 64)
    if S > 1:
        lse = gl.where(denom > 0, m + gl.log2(denom), -1e30)
        gl.store(
            LSE + (split * ROWS + row) * H + h,
            gl.convert_layout(lse, gl.constexpr(SliceLayout(1, g))),
        )
    mbarrier.invalidate(loadbar)
    mbarrier.invalidate(mmabar)


def make_umma(args, page, *, bn=64, bh=None, splits=None, bulk=False, ws=0):
    q, kv, blocks, table, req, pos, out = args
    rows, heads, _ = q.shape
    bh = bh or min(heads, 128)
    groups = heads // bh
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    nt = triton.cdiv(blocks.shape[-1] * page, bn)
    splits = splits or min(
        triton.next_power_of_2(nt), triton.next_power_of_2(triton.cdiv(sms, rows * groups))
    )
    desc = TensorDescriptor.from_tensor(
        kv,
        [page if bulk else 1, 128 if bulk and ws else 256],
        NVMMASharedLayout(128 if ws else 64, 8),
    )
    if splits > 1:
        part = torch.empty((splits, rows, heads, 192), dtype=torch.bfloat16, device=q.device)
        lse = torch.empty((splits, rows, heads), dtype=torch.float32, device=q.device)
    else:
        part = lse = out

    def launch():
        if ws:
            from .sparse_shared_kv_decode_ws import _ws

            _ws[(splits, groups, rows)](
                q,
                desc,
                blocks,
                table,
                req,
                pos,
                part,
                lse,
                table.shape[1],
                rows,
                heads,
                bh,
                bn,
                blocks.shape[1],
                splits,
                bulk,
                ws != 1,
                3,
                num_warps=4 if ws <= 2 else ws,
                maxnreg=120 if ws < 16 else 96,
            )
        else:
            _decode[(splits, groups, rows)](
                q,
                desc,
                blocks,
                table,
                req,
                pos,
                part,
                lse,
                table.shape[1],
                rows,
                heads,
                bh,
                bn,
                blocks.shape[1],
                splits,
                bulk,
                num_warps=4,
            )
        if splits > 1:
            _merge[(rows * heads, 6)](part, lse, out, rows, heads, 192, splits, 32, num_warps=4)
        return out

    return launch


def make_launch(args, page):
    """Select the latency/throughput decomposition from grid size, not context labels."""
    q, _, blocks, *_ = args
    rows, heads, _ = q.shape
    width = blocks.shape[1] * page
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    if width <= 128:
        # A single small head tile; extra CTA roles and a partial merge do not amortize.
        from .sparse_shared_kv_triton import make_launch as baseline

        return baseline(args, page)
    if rows <= 2:
        from .sparse_shared_kv_decode_warp import make_launch as make_warp

        return make_warp(args, page, bn=64, bh=16)
    if heads == 16:
        # 128 tokens as M in both products removes the 64-head padding on TP8.
        return make_umma(args, page, bn=128, bh=16, bulk=rows >= sms)
    if rows * 2 < sms // 2:
        # One or two native UMMA tiles per split, without persistent role startup.
        return make_umma(args, page, bn=128, bh=64, bulk=True)
    # Each 64-head tile now provides its own work. Split only when the native
    # grid is very small: repeated merge traffic costs more than a partial wave.
    return make_umma(args, page, bn=128 if rows < sms else 64, bh=64, bulk=True, splits=1, ws=2)
