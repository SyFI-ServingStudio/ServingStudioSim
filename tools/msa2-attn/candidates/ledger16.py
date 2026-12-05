"""Diagnostic additive ablations of the operational H16 kernel.

One TMA producer, one MMA issuer and
one softmax/correction warpgroup. QK of tile n+1 overlaps softmax/PV of n;
P is the right-hand operand of VᵀPᵀ and must reside in SMEM on SM100.
"""

import torch
import triton
import triton.profiler.language as pl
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
from profiling.runners.attention.sparse_shared_kv_pipeline import _fma2, _rescale_accumulator


@gluon.jit
def _load(
    desc,
    blocks,
    table,
    req_ptr,
    pos_ptr,
    C,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    stages: gl.constexpr,
    ks,
    ready,
    free,
    perpage: gl.constexpr,
    lookup: gl.constexpr,
    rung: gl.constexpr,
    witness,
    producer: gl.constexpr,
):
    if not perpage and producer != 0:
        return
    page_begin: gl.constexpr = producer * (B // P) // 2
    page_end: gl.constexpr = (producer + 1) * (B // P) // 2
    width: gl.constexpr = desc.block_type.shape[-1]
    row = gl.program_id(0)
    req = gl.load(req_ptr + row)
    idxlayout: gl.constexpr = BlockedLayout([1], [32], [1], [0])
    if lookup == 2 and rung != -2:
        ai = gl.arange(0, triton.next_power_of_2(K), layout=gl.constexpr(idxlayout))
        all_b = gl.load(blocks + row * K + ai, ai < K, other=-1)
        all_p = gl.load(table + req * C + all_b, all_b >= 0, other=-1)
    if rung == -1 and producer == 0:
        gl.store(witness + row * 16 * 192 + 32, gl.sum(all_p, 0))
    for i in range(triton.cdiv(K * P, B)):
        s = i % stages
        phase = (i // stages) & 1
        pl.enter_scope("load: wait ring")
        mbarrier.wait(free.index(s), phase ^ 1)
        pl.exit_scope("load: wait ring")
        pl.enter_scope("load: remap and TMA")
        bar = ready.index(s)
        sm = ks.index(s)
        if rung < 0:
            mbarrier.arrive(bar, count=1)
        else:
            mbarrier.expect(bar, (page_end - page_begin) * P * 256 if perpage else B * 256)
            if perpage:
                if lookup:
                    lane = gl.arange(0, B // P, layout=gl.constexpr(idxlayout))
                    cols = i * (B // P) + lane
                    if lookup == 2:
                        phys = gl.gather(
                            all_p, gl.minimum(cols, triton.next_power_of_2(K) - 1), axis=0
                        )
                        phys = gl.where(cols < K, phys, -1)
                    else:
                        logical = gl.load(blocks + row * K + cols, cols < K, other=-1)
                        phys = gl.load(table + req * C + logical, logical >= 0, other=-1)
                for b in gl.static_range(page_begin, page_end):
                    if lookup:
                        page = gl.sum(gl.where(lane == b, phys, 0), 0)
                    else:
                        col = i * (B // P) + b
                        block = gl.load(blocks + row * K + col, col < K, other=-1)
                        page = gl.load(table + req * C + block, block >= 0, other=-1)
                    for d in gl.static_range(256 // width):
                        tma.async_copy_global_to_shared(
                            desc,
                            [page * P, d * width],
                            bar,
                            sm.slice(d * width, width, dim=1).slice(b * P, P, dim=0),
                        )
            else:
                idx: gl.constexpr = SliceLayout(0, BlockedLayout([1, 4], [32, 1], [1, 1], [1, 0]))
                j = i * B + gl.arange(0, B, layout=gl.constexpr(idx))
                block = gl.load(blocks + row * K + j // P, j < K * P, other=-1)
                page = gl.load(table + req * C + block, block >= 0, other=-1)
                tma.async_gather(desc, page * P + j % P, 0, bar, sm)
        pl.exit_scope("load: remap and TMA")


@gluon.jit
def _pv(i, ks, ps, oa, ob, p_ready, free, stages: gl.constexpr, RUNG: gl.constexpr):
    s = i % stages
    ph = (i // 2) & 1
    side = i % 2
    pl.enter_scope("mma: wait P")
    mbarrier.wait(p_ready.index(side), ph)
    pl.exit_scope("mma: wait P")
    pl.enter_scope("mma: PV issue")
    if RUNG >= 3:
        k = ks.index(s)
        p = ps.index(side)
        tcgen05_mma(k.slice(64, 64, dim=1).permute((1, 0)), p, oa, use_acc=i != 0)
        tcgen05_mma(
            k.slice(128, 128, dim=1).permute((1, 0)),
            p,
            ob,
            use_acc=i != 0,
            mbarriers=[free.index(s)],
        )
    else:
        mbarrier.arrive(free.index(s), count=1)
    pl.exit_scope("mma: PV issue")


@gluon.jit
def _mma(
    q,
    q_ready,
    ks,
    ps,
    ss,
    oa,
    ob,
    ready,
    free,
    score_ready,
    p_ready,
    n: gl.constexpr,
    stages: gl.constexpr,
    RUNG: gl.constexpr,
):
    mbarrier.wait(q_ready, 0)
    for i in range(n):
        s = i % stages
        pl.enter_scope("mma: wait K")
        mbarrier.wait(ready.index(s), (i // stages) & 1)
        pl.exit_scope("mma: wait K")
        pl.enter_scope("mma: QK issue")
        if RUNG >= 1:
            for group in gl.static_range(4):
                tcgen05_mma(
                    ks.index(s).slice(((group + 1) % 4) * 64, 64, dim=1),
                    q.slice(((group + 1) % 4) * 64, 64, dim=1).permute((1, 0)),
                    ss.index(i % 2),
                    use_acc=group != 0,
                    mbarriers=[score_ready.index(i % 2)] if group == 3 else [],
                )
        else:
            mbarrier.arrive(score_ready.index(i % 2), count=1)
        pl.exit_scope("mma: QK issue")
        if i > 0:
            _pv(i - 1, ks, ps, oa, ob, p_ready, free, stages, RUNG)
    _pv(n - 1, ks, ps, oa, ob, p_ready, free, stages, RUNG)


@gluon.jit
def _merge_tile_masks(a, b):
    return a | b


@gluon.jit
def _soft(
    blocks,
    pos_ptr,
    out,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    ps,
    ss,
    oa,
    ob,
    score_ready,
    p_ready,
    free,
    oc,
    stages: gl.constexpr,
    SPEC: gl.constexpr,
    SOFT: gl.constexpr,
    RUNG: gl.constexpr,
    ctrl,
    tap: gl.constexpr,
):
    row = gl.program_id(0)
    pos = gl.load(pos_ptr + row)
    if SOFT == 0:
        soft: gl.constexpr = BlockedLayout([2, 1], [8, 4], [4, 1], [0, 1])
    elif SOFT == 1:
        soft: gl.constexpr = BlockedLayout([8, 1], [8, 4], [1, 4], [0, 1])
    elif SOFT == 2:
        soft: gl.constexpr = BlockedLayout([4, 1], [32, 1], [1, 4], [0, 1])
    elif SOFT == 3:
        soft: gl.constexpr = BlockedLayout([8, 1], [16, 2], [1, 4], [0, 1])
    else:
        soft: gl.constexpr = BlockedLayout([1, 8], [16, 2], [4, 1], [1, 0])
    g: gl.constexpr = BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    rs: gl.constexpr = get_tmem_reg_layout(
        gl.float32,
        (B, H),
        TensorMemoryLayout((B, H), 1),
        num_warps=4,
        instr_variant="16x64b" if H == 16 and B == 128 else "32x32b",
    )
    ra: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (64, H), TensorMemoryLayout((64, H), 1), num_warps=4, instr_variant="16x64b"
    )
    rb: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, H), TensorMemoryLayout((128, H), 1), num_warps=4, instr_variant="16x64b"
    )
    m = gl.full((H,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(0, soft)))
    den = gl.full((H,), 0, gl.float32, layout=gl.constexpr(SliceLayout(0, soft)))
    # Accumulate one FP32 sum per token lane. Rescaling commutes with the
    # token reduction, so only the epilogue needs to exchange partial sums.
    partial_den = gl.full((B, H), 0.0, gl.float32, layout=gl.constexpr(soft))
    n: gl.constexpr = triton.cdiv(K * P, B)
    # Mark only tiles containing padded or partially causal pages. Most
    # full-context rows then skip token-mask loads and score selection
    # while the producer prepares the next tile.
    mask_bits = 0
    if n <= 32:
        mask_layout: gl.constexpr = BlockedLayout([1], [32], [4], [0])
        slots = gl.arange(0, triton.next_power_of_2(n) * (B // P), layout=gl.constexpr(mask_layout))
        logical_page = gl.load(blocks + row * K + slots, slots < K, other=-1)
        incomplete = (logical_page < 0) | (logical_page * P + P - 1 > pos)
        mask_bits = gl.reduce(incomplete.to(gl.int32) << (slots // (B // P)), 0, _merge_tile_masks)
    for i in range(n):
        pl.enter_scope("softmax: wait S")
        mbarrier.wait(score_ready.index(i % 2), (i // 2) & 1)
        pl.exit_scope("softmax: wait S")
        pl.enter_scope("softmax: mask max exp2 sum")
        if RUNG >= 2:
            scores = gl.convert_layout(ss.index(i % 2).load(rs), soft)
            valid = gl.full((B,), True, gl.int1, layout=gl.constexpr(SliceLayout(1, soft)))
            if n > 32 or (mask_bits & (1 << i)) != 0:
                j = i * B + gl.arange(0, B, layout=gl.constexpr(SliceLayout(1, soft)))
                b = gl.load(blocks + row * K + j // P, j < K * P, other=-1)
                valid = (b >= 0) & (b * P + j % P <= pos)
                scores = gl.where(valid[:, None], scores, -float("inf"))
            top = gl.maximum(m, gl.max(scores, 0))
            new = top
            alpha = gl.exp2((m - new) * (1.4426950408889634 / 16.0))
            m = new
            if tap == 0:
                den = m  # The final max depends on every tile; retained by the witness.
            else:
                if tap == 1:
                    p = gl.where(valid[:, None], scores - m[None, :], 0.0)
                else:
                    p = gl.exp2(
                        _fma2(
                            scores,
                            1.4426950408889634 / 16.0,
                            gl.fma(m, -1.4426950408889634 / 16.0, 5.0)[None, :],
                        )
                    )

                if tap >= 3:
                    ps.index(i % 2).store(p.to(gl.float8e4nv))
                    fence_async_shared()
            pl.exit_scope("softmax: mask max exp2 sum")
            pl.enter_scope("softmax: correct O")
            if RUNG >= 3 and i > 0:
                mbarrier.wait(free.index((i - 1) % stages), ((i - 1) // stages) & 1)
                _rescale_accumulator(oc, alpha, H)
        mbarrier.arrive(p_ready.index(i % 2), count=1)
        if RUNG >= 2 and tap != 0:
            partial_den = _fma2(partial_den, alpha[None, :], p)
        pl.exit_scope("softmax: correct O")
    mbarrier.wait(free.index((n - 1) % stages), ((n - 1) // stages) & 1)
    if RUNG >= 2 and tap != 0:
        den = gl.sum(partial_den, 0)
    pl.enter_scope("epilogue: normalize and store")
    if RUNG >= 4:
        if RUNG == 5:
            enabled = gl.load(ctrl) != 0
        else:
            enabled = True
        if enabled:
            inv_den = 1.0 / gl.maximum(den, 1e-30)
            a = oa.load(ra) * gl.convert_layout(inv_den, gl.constexpr(SliceLayout(0, ra)))[None, :]
            b = ob.load(rb) * gl.convert_layout(inv_den, gl.constexpr(SliceLayout(0, rb)))[None, :]
            a = gl.convert_layout(gl.permute(a, (1, 0)), g)
            b = gl.convert_layout(gl.permute(b, (1, 0)), g)
            h = gl.arange(0, H, layout=gl.constexpr(SliceLayout(1, g)))
            da = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, g)))
            db = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, g)))
            gl.store(out + (row * H + h[:, None]) * 192 + da[None, :], a)
            gl.store(out + (row * H + h[:, None]) * 192 + 64 + db[None, :], b)
    else:
        # One small witness (not a full epilogue). QK and PV are side-effecting
        # TMEM MMAs; each iteration must arrive its live barrier.
        hs = gl.arange(0, H, layout=gl.constexpr(SliceLayout(0, soft)))
        gl.store(out + (row * H) * 192 + hs, den)
    pl.exit_scope("epilogue: normalize and store")


@gluon.jit
def _pipeline(
    QDESC,
    DESC,
    BLOCK,
    TAB,
    REQ,
    POS,
    OUT,
    CTRL,
    C,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    ST: gl.constexpr,
    PP: gl.constexpr,
    SPEC: gl.constexpr,
    LOOKUP: gl.constexpr,
    SOFT: gl.constexpr,
    RUNG: gl.constexpr,
    TAP: gl.constexpr,
):
    row = gl.program_id(0)
    kl: gl.constexpr = DESC.layout
    q = gl.allocate_shared_memory(gl.float8e4nv, [H, 256], kl)
    q_ready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(q_ready, count=1)
    mbarrier.expect(q_ready, H * 256)
    tma.async_copy_global_to_shared(QDESC, [row * H, 0], q_ready, q)
    k = gl.allocate_shared_memory(gl.float8e4nv, [ST, B, 256], kl)
    p = gl.allocate_shared_memory(
        gl.float8e4nv, [2, B, H], NVMMASharedLayout(64, 8, transposed=True)
    )
    ss = allocate_tensor_memory(gl.float32, [2, B, H], TensorMemoryLayout((B, H), 1))
    oc = allocate_tensor_memory(gl.float32, [128, 2 * H], TensorMemoryLayout((128, 2 * H), 1))
    oa = oc._reinterpret(gl.float32, [64, 4 * H], TensorMemoryLayout((64, H), 1)).slice(0, H)
    ob = oc.slice(H, H)
    ready = gl.allocate_shared_memory(gl.int64, [ST, 1], mbarrier.MBarrierLayout())
    free = gl.allocate_shared_memory(gl.int64, [ST, 1], mbarrier.MBarrierLayout())
    sr = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    pr = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(ST):
        mbarrier.init(ready.index(i), count=2 if PP else 1)
        mbarrier.init(free.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(sr.index(i), count=1)
        mbarrier.init(pr.index(i), count=1)
    gl.warp_specialize(
        [
            (
                _soft,
                (
                    BLOCK,
                    POS,
                    OUT,
                    H,
                    K,
                    P,
                    B,
                    p,
                    ss,
                    oa,
                    ob,
                    sr,
                    pr,
                    free,
                    oc,
                    ST,
                    SPEC,
                    SOFT,
                    RUNG,
                    CTRL,
                    TAP,
                ),
            ),
            (
                _load,
                (
                    DESC,
                    BLOCK,
                    TAB,
                    REQ,
                    POS,
                    C,
                    K,
                    P,
                    B,
                    ST,
                    k,
                    ready,
                    free,
                    PP,
                    LOOKUP,
                    RUNG,
                    OUT,
                    0,
                ),
            ),
            (
                _load,
                (
                    DESC,
                    BLOCK,
                    TAB,
                    REQ,
                    POS,
                    C,
                    K,
                    P,
                    B,
                    ST,
                    k,
                    ready,
                    free,
                    PP,
                    LOOKUP,
                    RUNG,
                    OUT,
                    1,
                ),
            ),
            (
                _mma,
                (
                    q,
                    q_ready,
                    k,
                    p,
                    ss,
                    oa,
                    ob,
                    ready,
                    free,
                    sr,
                    pr,
                    triton.cdiv(K * P, B),
                    ST,
                    RUNG,
                ),
            ),
        ],
        [1, 1, 1],
        [32, 32, 32],
    )
    mbarrier.invalidate(q_ready)
    for i in gl.static_range(ST):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(free.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(sr.index(i))
        mbarrier.invalidate(pr.index(i))


def make_launch(
    args,
    page,
    *,
    perpage=True,
    stages=3,
    spec=True,
    swiz=128,
    width=256,
    bn=128,
    lookup=2,
    soft=1,
    rung=4,
    store=True,
    tap=3,
):
    q, kv, blocks, table, req, pos, out = args
    rows, h, d = q.shape
    ctrl = torch.tensor(int(store), device=q.device, dtype=torch.int32)
    desc = TensorDescriptor.from_tensor(
        kv, [page, width] if perpage else [1, d], NVMMASharedLayout(swiz, 8)
    )

    q_desc = TensorDescriptor.from_tensor(q.view(-1, d), [h, d], NVMMASharedLayout(swiz, 8))

    def launch():
        _pipeline[(rows,)](
            q_desc,
            desc,
            blocks,
            table,
            req,
            pos,
            out,
            ctrl,
            table.shape[1],
            h,
            blocks.shape[1],
            page,
            bn,
            stages,
            perpage,
            spec,
            lookup,
            soft,
            rung,
            tap,
            num_warps=4,
            maxnreg=120,
        )
        return out

    return launch
