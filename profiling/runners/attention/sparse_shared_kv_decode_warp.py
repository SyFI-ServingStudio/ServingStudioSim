"""One small tile per CTA; native warp FP8 MMA for latency-dominated decode."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

from .sparse_shared_kv_triton import _merge


@gluon.jit
def _warp(
    Q,
    KV,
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
    W: gl.constexpr,
):
    split, hg, row = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    g: gl.constexpr = BlockedLayout([1, 16], [4, 8], [W, 1], [1, 0])
    mma: gl.constexpr = NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, W], instr_shape=[16, 8]
    )
    a: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma, k_width=4)
    b: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma, k_width=4)
    soft: gl.constexpr = BlockedLayout([1, 2], [4, 8], [1, W], [1, 0])
    h = hg * BH + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, g)))
    dim = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, g)))
    q = gl.convert_layout(gl.load(Q + ((row * H + h[:, None]) * 256 + dim[None, :])), a)
    req = gl.load(REQ + row)
    pos = gl.load(POS + row)
    m = gl.full((BH,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(1, soft)))
    den = gl.full((BH,), 0, gl.float32, layout=gl.constexpr(SliceLayout(1, soft)))
    acc = gl.full((BH, 256), 0, gl.float32, layout=gl.constexpr(mma))
    for i in range(triton.cdiv(triton.cdiv(K * 16, BN), S)):
        j = (split + i * S) * BN + gl.arange(0, BN, layout=gl.constexpr(SliceLayout(1, g)))
        ids = gl.load(B + row * K + j // 16, j < K * 16, other=-1)
        valid = (ids >= 0) & (ids * 16 + j % 16 <= pos)
        page = gl.load(TAB + req * C + ids, valid, other=0)
        k = gl.load(
            KV + ((page * 16 + j % 16).to(gl.int64)[:, None] * 256 + dim[None, :]),
            valid[:, None],
            other=0.0,
        )
        s = mma_v2(
            q,
            gl.convert_layout(gl.permute(k, (1, 0)), b),
            gl.full((BH, BN), 0, gl.float32, layout=gl.constexpr(mma)),
        )
        scores = gl.convert_layout(s, soft) * (1.4426950408889634 / 16.0)
        good = gl.convert_layout(valid, gl.constexpr(SliceLayout(0, soft)))
        scores = gl.where(good[None, :], scores, -float("inf"))
        new = gl.maximum(m, gl.max(scores, 1))
        alpha = gl.exp2(m - new)
        m = new
        p = gl.exp2(scores - m[:, None])
        den = den * alpha + gl.sum(p, 1)
        acc = mma_v2(
            gl.convert_layout(p.to(gl.float8e4nv), a),
            gl.convert_layout(k, b),
            acc * gl.convert_layout(alpha, gl.constexpr(SliceLayout(1, mma)))[:, None],
        )
    result = gl.convert_layout(
        acc / gl.convert_layout(gl.maximum(den, 1e-30), gl.constexpr(SliceLayout(1, mma)))[:, None],
        g,
    )
    gl.store(
        PART + ((split * ROWS + row) * H + h[:, None]) * 192 + dim[None, :] - 64,
        result,
        dim[None, :] >= 64,
    )
    if S > 1:
        gl.store(
            LSE + (split * ROWS + row) * H + h,
            gl.convert_layout(
                gl.where(den > 0, m + gl.log2(den), -1e30), gl.constexpr(SliceLayout(1, g))
            ),
        )


def make_launch(args, page, *, bn=32, bh=16, s=0, w=4):
    q, kv, blocks, table, req, pos, out = args
    rows, h, _ = q.shape
    k = blocks.shape[1]
    s = s or triton.next_power_of_2(triton.cdiv(k * 16, bn))
    groups = h // bh
    if s > 1:
        part = torch.empty((s, rows, h, 192), device=q.device, dtype=torch.bfloat16)
        lse = torch.empty((s, rows, h), device=q.device, dtype=torch.float32)
    else:
        part = lse = out

    def launch():
        _warp[(s, groups, rows)](
            q,
            kv,
            blocks,
            table,
            req,
            pos,
            part,
            lse,
            table.shape[1],
            rows,
            h,
            bh,
            bn,
            k,
            s,
            w,
            num_warps=w,
        )
        if s > 1:
            _merge[(rows * h, 6)](part, lse, out, rows, h, 192, s, 32, num_warps=4)
        return out

    return launch
