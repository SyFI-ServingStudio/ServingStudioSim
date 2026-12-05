"""Persistent CTA-grid scheduling experiment; inner roles retain row ownership."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import NVMMASharedLayout
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from profiling.runners.attention.sparse_shared_kv_ping import _ping
from profiling.runners.attention.sparse_shared_kv_pipeline import _pipeline


@gluon.jit
def _persistent(
    Q,
    DESC,
    RAW_Q,
    KV,
    BLOCK,
    TAB,
    REQ,
    POS,
    OUT,
    C,
    R,
    H: gl.constexpr,
    K: gl.constexpr,
    P: gl.constexpr,
    B: gl.constexpr,
    ST: gl.constexpr,
    MODE: gl.constexpr,
    HT: gl.constexpr,
    EMU: gl.constexpr,
):
    stride = gl.num_programs(0)
    # The i-th CTA walks rows i, i + gridDim.x, ...; agree on one complete
    # causal row before any partition begins reusing its TMEM / stage ring.
    for tile in range((R - gl.program_id(0) + stride - 1) // stride):
        off = tile * stride
        if MODE == 0:
            _pipeline(
                Q,
                DESC,
                RAW_Q,
                KV,
                BLOCK + off * K,
                TAB,
                REQ + off,
                POS + off,
                OUT + off * H * 192,
                C,
                H,
                K,
                P,
                B,
                ST,
                True,
                True,
                q_row_offset=off,
            )
        else:
            _ping(
                Q + off * H * 256,
                DESC,
                BLOCK + off * K,
                TAB,
                REQ + off,
                POS + off,
                OUT + off * H * 192,
                C,
                H,
                HT,
                K,
                P,
                B,
                ST,
                EMU,
                False,
                MODE == 2,
            )


def make_launch(args, page, *, mode=0, stages=3, waves=1, bn=128, headtile=None, emu=False):
    q, kv, blocks, table, req, pos, out = args
    rows, h, d = q.shape
    ht = headtile or h
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    grid = (min(rows, max(1, sms * waves // (h // ht))), h // ht)
    desc = TensorDescriptor.from_tensor(kv, [page, 64], NVMMASharedLayout(64, 8))

    q_arg = (
        TensorDescriptor.from_tensor(q.view(-1, d), [h, d], NVMMASharedLayout(64, 8))
        if mode == 0
        else q
    )

    def launch():
        _persistent[grid](
            q_arg,
            desc,
            q,
            kv,
            blocks,
            table,
            req,
            pos,
            out,
            table.shape[1],
            rows,
            h,
            blocks.shape[1],
            page,
            bn,
            stages,
            mode,
            ht,
            emu,
            num_warps=4,
            maxnreg=120,
        )
        return out

    return launch
