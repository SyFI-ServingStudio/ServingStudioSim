"""Unregistered H128 experiment on FlashInfer 0.6.11.post3 + CUTLASS DSL 4.5.1.

One selected row becomes one paged sequence. Time its page compaction as well
as the 2-CTA attention. Use only the unsplit path: the upstream 512-dim
reducer writes 128*ceil(192/128) lanes without a V<192 predicate.
"""

import argparse

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from flashinfer.cute_dsl.attention.mla_config import MLAConfig
from flashinfer.cute_dsl.attention.mla_decode_fp8 import BlackwellMultiLatentAttentionForwardFP8
from flashinfer.cute_dsl.attention.wrappers import batch_mla as mla

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


class Paged192Config(MLAConfig):
    @property
    def mma_qk_tiler(self):
        return 128, 128, 64


@triton.jit
def _select(B, TAB, REQ, POS, TABLE, LENGTHS, OUT, C, K: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, BK)
    b = tl.load(B + r * K + j, j < K, other=-1)
    pos = tl.load(POS + r)
    req = tl.load(REQ + r)
    nt = tl.where(b >= 0, tl.minimum(tl.maximum(pos - b * 16 + 1, 0), 16), 0)
    full = nt == 16
    phys = tl.load(TAB + req * C + b, nt > 0, other=0)
    idx = tl.cumsum(full.to(tl.int32)) - 1
    tl.store(TABLE + r * BK + idx, phys, full)
    tl.store(TABLE + r * BK + tl.sum(full.to(tl.int32), 0) + j * 0, phys, (nt > 0) & ~full)
    n = tl.sum(nt, 0)
    tl.store(LENGTHS + r, n)
    if n == 0:
        for h in range(128):
            d = tl.arange(0, 256)
            tl.store(OUT + (r * 128 + h) * 192 + d, 0.0, mask=d < 192)


def make_launch(args):
    q, kv, b, tab, req, pos, o = args
    r, h, _ = q.shape
    k = b.shape[-1]
    bk = max(8, triton.next_power_of_2(k))
    if h != 128:
        raise ValueError("Only H=128 has been verified for the CuTe backend")
    cfg = Paged192Config(
        acc_dtype=cutlass.Float32,
        lse_dtype=cutlass.Float32,
        latent_dim=192,
        rope_dim=64,
        mma_qk_tiler_mn=(128, 128),
        mma_pv_tiler_mn=(128, 64),
        max_active_clusters=mla.get_max_active_clusters(2),
        page_size=16,
        skip_correction_threshold=0.0,
        is_persistent=False,
        is_var_seq=True,
        is_var_split_kv=False,
        enable_pdl=False,
        is_fp8=True,
        mma_o_stage=2,
    )
    cls = BlackwellMultiLatentAttentionForwardFP8(cfg)
    fakes = mla._make_mla_fake_tensors(cutlass.Float8E4M3FN, cutlass.BFloat16, True, False)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    obj = cute.compile(
        cls,
        *fakes[:8],
        cutlass.Int32(1),
        *fakes[8:],
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        None,
        stream,
        options="--enable-tvm-ffi --opt-level 2",
    )
    table = torch.zeros(r, bk, dtype=torch.int32, device="cuda")
    lens = torch.empty(r, dtype=torch.int32, device="cuda")
    lse = torch.empty(r, 1, h, device="cuda")
    q = q.unsqueeze(1)
    kv = kv.view(-1, 16, 256)
    o = o.unsqueeze(1)

    def fn():
        _select[(r,)](b, tab, req, pos, table, lens, o, tab.shape[1], k, bk)
        obj(
            q[..., 64:],
            q[..., :64],
            kv[..., 64:],
            kv[..., :64],
            table,
            o,
            lse,
            None,
            1,
            lens,
            None,
            1.0 / 16.0,
            1.0,
            None,
        )

    return fn


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, nargs="+", default=[9, 72, 512])
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--stress", action="store_true")
    opt = p.parse_args()
    for rows in opt.rows:
        args = make_inputs(rows, opt.context, 128, 256, 192, 16, 128, 9)
        q, kv, b, tab, req, pos, o = args
        if opt.stress:
            b[0, :] = -1
            b[-1, :] = -1
            b[-1, -1] = 0
            pos[-1] = 0
            b[1:-1:2, ::2] = -1
            pos[1:-1:2] //= 2
        ix = list(range(rows)) if opt.stress else sorted({0, rows // 2, rows - 1})
        ex = torch.stack([reference(args, 16, i) for i in ix])
        o.fill_(float("nan"))
        fn = make_launch(args)
        fn()
        torch.cuda.synchronize()
        check_output(o[ix], ex)
        print(
            "CUTE",
            rows,
            opt.context,
            Timer.cupti(fn, warmup=3, min_duration_ms=5, max_rep=80) * 1000,
            flush=True,
        )
