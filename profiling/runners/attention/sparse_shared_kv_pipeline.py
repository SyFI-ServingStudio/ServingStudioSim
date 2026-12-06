"""Warp-specialized swapAB prefill. Two page-loading warps, one MMA issuer and
one softmax/correction warpgroup. QK of tile n+1 overlaps softmax/PV of n;
P is the right-hand operand of VᵀPᵀ and must reside in SMEM on SM100.
"""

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
    lookup: gl.constexpr = 0,
    producer: gl.constexpr = 0,
    producers: gl.constexpr = 1,
    traced_producer: gl.constexpr = 0,
):
    if not perpage and producer != 0:
        return
    page_begin: gl.constexpr = producer * (B // P) // producers
    page_end: gl.constexpr = (producer + 1) * (B // P) // producers
    width: gl.constexpr = desc.block_type.shape[-1]
    row = gl.program_id(0)
    req = gl.load(req_ptr + row)
    idxlayout: gl.constexpr = BlockedLayout([1], [32], [1], [0])
    if lookup == 2:
        ai = gl.arange(0, triton.next_power_of_2(K), layout=gl.constexpr(idxlayout))
        all_b = gl.load(blocks + row * K + ai, ai < K, other=-1)
        all_p = gl.load(table + req * C + all_b, all_b >= 0, other=-1)
    for i in range(triton.cdiv(K * P, B)):
        s = i % stages
        phase = (i // stages) & 1
        # Proton cannot lower two separately instrumented copies of this warp role.
        if producer == traced_producer:
            pl.enter_scope("load: wait ring")
        mbarrier.wait(free.index(s), phase ^ 1)
        if producer == traced_producer:
            pl.exit_scope("load: wait ring")
            pl.enter_scope("load: remap and TMA")
        bar = ready.index(s)
        sm = ks.index(s)
        mbarrier.expect(bar, (page_end - page_begin) * P * 256 if perpage else B * 256)
        if perpage:
            if lookup:
                lane = gl.arange(0, B // P, layout=gl.constexpr(idxlayout))
                cols = i * (B // P) + lane
                if lookup == 2:
                    phys = gl.gather(all_p, gl.minimum(cols, triton.next_power_of_2(K) - 1), axis=0)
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
        if producer == traced_producer:
            pl.exit_scope("load: remap and TMA")


@gluon.jit
def _pv(i, ks, ps, oa, ob, p_ready, out_done, free, stages: gl.constexpr):
    s = i % stages
    ph = (i // 2) & 1
    side = i % 2
    pl.enter_scope("mma: wait P")
    mbarrier.wait(p_ready.index(side), ph)
    pl.exit_scope("mma: wait P")
    pl.enter_scope("mma: PV issue")
    k = ks.index(s)
    p = ps.index(side)
    tcgen05_mma(k.slice(64, 64, dim=1).permute((1, 0)), p, oa, use_acc=i != 0)
    if out_done is None:
        done = [free.index(s)]
    else:
        done = [out_done.index(side), free.index(s)]
    tcgen05_mma(
        k.slice(128, 128, dim=1).permute((1, 0)),
        p,
        ob,
        use_acc=i != 0,
        mbarriers=done,
    )
    pl.exit_scope("mma: PV issue")


@gluon.jit
def _mma(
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
    stages: gl.constexpr,
    q_ready=None,
    rotary_last: gl.constexpr = False,
):
    if q_ready is not None:
        mbarrier.wait(q_ready, 0)
    for i in range(n):
        s = i % stages
        pl.enter_scope("mma: wait K")
        mbarrier.wait(ready.index(s), (i // stages) & 1)
        pl.exit_scope("mma: wait K")
        pl.enter_scope("mma: QK issue")
        if rotary_last:
            # Add the common rotary component to the value-channel dot once.
            for group in gl.static_range(4):
                tcgen05_mma(
                    ks.index(s).slice(((group + 1) % 4) * 64, 64, dim=1),
                    q.slice(((group + 1) % 4) * 64, 64, dim=1).permute((1, 0)),
                    ss.index(i % 2),
                    use_acc=group != 0,
                    mbarriers=[score_ready.index(i % 2)] if group == 3 else [],
                )
        else:
            tcgen05_mma(
                ks.index(s),
                q.permute((1, 0)),
                ss.index(i % 2),
                use_acc=False,
                mbarriers=[score_ready.index(i % 2)],
            )
        pl.exit_scope("mma: QK issue")
        if i > 0:
            _pv(i - 1, ks, ps, oa, ob, p_ready, out_done, free, stages)
    _pv(n - 1, ks, ps, oa, ob, p_ready, out_done, free, stages)


@gluon.jit
def _merge_tile_masks(a, b):
    return a | b


@gluon.jit
def _scale_output(values, alpha):
    return gl.inline_asm_elementwise(
        asm=(
            "{ .reg .b64 x, scale; mov.b64 x,{$2,$3}; mov.b64 scale,{$4,$5}; "
            "mul.rn.f32x2 x,x,scale; mov.b64 {$0,$1},x; }"
        ),
        constraints="=f,=f,f,f,f,f",
        args=[values, alpha],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _fma2(a, b, c):
    return gl.inline_asm_elementwise(
        asm="{ .reg .b64 a,b,c,o; mov.b64 a,{$2,$3}; mov.b64 b,{$4,$5}; "
        "mov.b64 c,{$6,$7}; fma.rn.f32x2 o,a,b,c; mov.b64 {$0,$1},o; }",
        constraints="=f,=f,f,f,f,f,f,f",
        args=[a, b, c],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _rescale_accumulator(accumulator, alpha, H: gl.constexpr):
    # The two PV panels occupy adjacent head-column ranges in TMEM.
    reg_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, 2 * H), TensorMemoryLayout((128, 2 * H), 1), 4, instr_variant="32x32b"
    )
    head_layout: gl.constexpr = SliceLayout(0, reg_layout)
    head_index = gl.arange(0, 2 * H, layout=gl.constexpr(head_layout)) % H
    full_alpha = gl.gather(gl.convert_layout(alpha, gl.constexpr(head_layout)), head_index, axis=0)
    accumulator.store(_scale_output(accumulator.load(reg_layout), full_alpha[None, :]))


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
    SOFT: gl.constexpr = 0,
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
    rb: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (128, H), TensorMemoryLayout((128, H), 1), num_warps=4, instr_variant="16x64b"
    )
    m = gl.full((H,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(0, soft)))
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
        pl.enter_scope("softmax: scores to P")
        scores = gl.convert_layout(ss.index(i % 2).load(rs), soft)
        if n > 32 or (mask_bits & (1 << i)) != 0:
            j = i * B + gl.arange(0, B, layout=gl.constexpr(SliceLayout(1, soft)))
            b = gl.load(blocks + row * K + j // P, j < K * P, other=-1)
            valid = (b >= 0) & (b * P + j % P <= pos)
            scores = gl.where(valid[:, None], scores, -float("inf"))
        tile_max = gl.max(scores, 0)
        # Both PV and the denominator use the same power-of-two P scale.
        new_max = gl.maximum(m, tile_max)
        log2_scale: gl.constexpr = 1.4426950408889634 / 16.0
        alpha = gl.exp2((m - new_max) * log2_scale)
        m = new_max
        bias = gl.fma(m, -log2_scale, 5.0)
        p = gl.exp2(_fma2(scores, log2_scale, bias[None, :]))

        ps.index(i % 2).store(p.to(gl.float8e4nv))
        fence_async_shared()
        pl.exit_scope("softmax: scores to P")
        pl.enter_scope("softmax: correct O")
        if i > 0:
            # Completing PV both releases the K stage and makes O readable.
            mbarrier.wait(free.index((i - 1) % stages), ((i - 1) // stages) & 1)
            _rescale_accumulator(oc, alpha, H)
        mbarrier.arrive(p_ready.index(i % 2), count=1)
        pl.exit_scope("softmax: correct O")
        partial_den = _fma2(partial_den, alpha[None, :], p)
    mbarrier.wait(free.index((n - 1) % stages), ((n - 1) // stages) & 1)
    den = gl.sum(partial_den, 0)
    pl.enter_scope("epilogue: normalize and store")
    inv_den = 1.0 / gl.maximum(den, 1e-30)
    ra: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (64, H), TensorMemoryLayout((64, H), 1), 4, instr_variant="16x64b"
    )
    a = oa.load(ra) * gl.convert_layout(inv_den, gl.constexpr(SliceLayout(0, ra)))[None, :]
    b = ob.load(rb) * gl.convert_layout(inv_den, gl.constexpr(SliceLayout(0, rb)))[None, :]
    a = gl.convert_layout(gl.permute(a, (1, 0)), g)
    b = gl.convert_layout(gl.permute(b, (1, 0)), g)
    h = gl.arange(0, H, layout=gl.constexpr(SliceLayout(1, g)))
    db = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, g)))
    da = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, g)))
    gl.store(out + (row * H + h[:, None]) * 192 + da[None, :], a)
    gl.store(out + (row * H + h[:, None]) * 192 + 64 + db[None, :], b)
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
    C,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    ST: gl.constexpr,
    PP: gl.constexpr,
    LOOKUP: gl.constexpr = 0,
    SOFT: gl.constexpr = 0,
    q_row_offset=0,
    TRACED_PRODUCER: gl.constexpr = 0,
):
    row = gl.program_id(0)
    kl: gl.constexpr = DESC.layout
    q = gl.allocate_shared_memory(gl.float8e4nv, [H, 256], kl)
    q_ready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(q_ready, count=1)
    mbarrier.expect(q_ready, H * 256)
    tma.async_copy_global_to_shared(QDESC, [(row + q_row_offset) * H, 0], q_ready, q)
    k = gl.allocate_shared_memory(gl.float8e4nv, [ST, B, 256], kl)
    p = gl.allocate_shared_memory(
        gl.float8e4nv, [2, B, H], NVMMASharedLayout(64, 8, transposed=True)
    )
    ss = allocate_tensor_memory(gl.float32, [2, B, H], TensorMemoryLayout((B, H), 1))
    oc = allocate_tensor_memory(gl.float32, [128, 2 * H], TensorMemoryLayout((128, 2 * H), 1))
    # The M=64 and M=128 PV instructions write disjoint TMEM columns.
    # A 128-row view covers both for one packed load, scale and store.
    small_layout: gl.constexpr = TensorMemoryLayout((64, H), 1)
    oa = oc._reinterpret(gl.float32, [64, 4 * H], small_layout).slice(0, H)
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
            (_soft, (BLOCK, POS, OUT, H, K, P, B, p, ss, oa, ob, sr, pr, free, oc, ST, SOFT)),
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
                    0,
                    2,
                    TRACED_PRODUCER,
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
                    1,
                    2,
                    TRACED_PRODUCER,
                ),
            ),
            (
                _mma,
                (
                    q,
                    k,
                    p,
                    ss,
                    oa,
                    ob,
                    ready,
                    free,
                    sr,
                    pr,
                    None,
                    triton.cdiv(K * P, B),
                    ST,
                    q_ready,
                    True,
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
    perpage=False,
    stages=3,
    swiz=64,
    width=64,
    bn=128,
    lookup=0,
    soft=0,
    traced_producer=0,
):
    q, kv, blocks, table, req, pos, out = args
    rows, h, d = q.shape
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
            table.shape[1],
            h,
            blocks.shape[1],
            page,
            bn,
            stages,
            perpage,
            lookup,
            soft,
            TRACED_PRODUCER=traced_producer,
            num_warps=4,
            maxnreg=120,
        )
        return out

    return launch
