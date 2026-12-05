"""Turn row-local block selections into valid virtual paged sequences on-device."""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def _e4m3(byte, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Int32(byte).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 a,h,f,u; .reg .b32 v; mov.b32 {a,h},$1; "
            "cvt.rn.f16x2.e4m3x2 v,a; mov.b32 {f,u},v; cvt.f32.f16 $0,f; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _noncompact_row(q, kv, ids, table, out, row, req, pos, lane):
    # Genuine block top-k is a set and never enters this branch. A generic
    # caller can repeat the partial local page. A paged sequence has just one
    # causal tail, so handle that exceptional row directly rather than expose
    # future keys or require another launch on every normal call.
    for h in range(out.shape[1]):
        qq = cute.make_rmem_tensor(8, Float32)
        for d in cutlass.range_constexpr(8):
            qq[d] = _e4m3(q[row, h, lane + d * 32])
        m = Float32(-1e30)
        den = Float32(0.0)
        acc = cute.make_rmem_tensor(6, Float32)
        acc.fill(0.0)
        for i in range(ids.shape[1]):
            b = ids[row, i]
            if b >= 0 and b * 16 <= pos:
                ph = table[req, b]
                count = min(16, pos - b * 16 + 1)
                for t in range(count):
                    key = cute.make_rmem_tensor(8, Float32)
                    score = Float32(0.0)
                    for d in cutlass.range_constexpr(8):
                        key[d] = _e4m3(kv[ph * 16 + t, lane + d * 32])
                        score += qq[d] * key[d]
                    score = cute.arch.warp_reduction_sum(score) * (1.4426950408889634 / 16.0)
                    nm = cute.arch.fmax(m, score)
                    a = cute.math.exp2(m - nm, fastmath=True)
                    p = cute.math.exp2(score - nm, fastmath=True)
                    for d in cutlass.range_constexpr(6):
                        acc[d] = acc[d] * a + p * key[d + 2]
                    den = den * a + p
                    m = nm
        for d in cutlass.range_constexpr(6):
            out[row, h, d * 32 + lane] = (acc[d] / cute.arch.fmax(den, 1e-30)).to(out.element_type)


class SelectedPages:
    @cute.kernel
    def map_pages(
        self,
        ids: cute.Tensor,
        table: cute.Tensor,
        requests: cute.Tensor,
        positions: cute.Tensor,
        packed: cute.Tensor,
        lengths: cute.Tensor,
        out: cute.Tensor,
        q: cute.Tensor,
        kv: cute.Tensor,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        ctx = positions[row]
        req = requests[row]
        k = ids.shape[1]
        nfull = Int32(0)
        nlocal = Int32(0)
        local = -Int32(1)
        phys = cute.make_rmem_tensor(cute.ceil_div(k, 32), Int32)
        valid = cute.make_rmem_tensor(cute.ceil_div(k, 32), Int32)
        # Expose independent index/table reads before issuing any scatter stores.
        for chunk in cutlass.range_constexpr(cute.ceil_div(k, 32)):
            i = chunk * 32 + lane
            b = Int32(-1)
            if i < k:
                b = ids[row, i]
            n = Int32(0)
            if b >= 0:
                n = min(max(ctx - b * 16 + 1, 0), 16)
            ph = Int32(0)
            if n > 0:
                ph = table[req, b]
            phys[chunk] = ph
            valid[chunk] = n
        for chunk in cutlass.range_constexpr(cute.ceil_div(k, 32)):
            n = valid[chunk]
            ph = phys[chunk]
            ballot = cute.arch.vote_ballot_sync(n == 16)
            dest = nfull + cute.arch.popc(ballot & ((Int32(1) << lane) - 1))
            if n == 16:
                packed[row, dest] = ph
            part = (n > 0) & (n < 16)
            if part:
                local = ph
            nlocal += cute.arch.popc(cute.arch.vote_ballot_sync(part)) * (ctx % 16 + 1)
            nfull += cute.arch.popc(ballot)
        if local >= 0 and nlocal <= ctx % 16 + 1:
            packed[row, nfull] = local
        repeated_tail = nlocal > ctx % 16 + 1
        length = Int32(0) if repeated_tail else nfull * 16 + nlocal
        if tid == 0:
            lengths[row] = length
        if repeated_tail:
            _noncompact_row(q, kv, ids, table, out, row, req, ctx, lane)
        elif length == 0:
            # The unsplit FlashInfer CTA skips K=0; emit the contract's exact zero.
            for h in range(out.shape[1]):
                for i in cutlass.range_constexpr(6):
                    out[row, h, i * 32 + lane] = cutlass.BFloat16(0.0)

    @cute.jit
    def __call__(
        self,
        ids: cute.Tensor,
        table: cute.Tensor,
        requests: cute.Tensor,
        positions: cute.Tensor,
        packed: cute.Tensor,
        lengths: cute.Tensor,
        out: cute.Tensor,
        q: cute.Tensor,
        kv: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.map_pages(ids, table, requests, positions, packed, lengths, out, q, kv).launch(
            grid=(ids.shape[0], 1, 1), block=(32, 1, 1), stream=stream
        )


@lru_cache(maxsize=16)
def compiled_map(device, k):
    import torch

    with torch.cuda.device(device):
        r = cute.sym_int()
        kb = max(8, 1 << (k - 1).bit_length())
        reqs = cute.sym_int()
        ctx = cute.sym_int()
        h = cute.sym_int()

        def td(dtype, shape):
            return cute.runtime.make_fake_compact_tensor(
                dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=4
            )

        args = [
            td(Int32, (r, k)),
            td(Int32, (reqs, ctx)),
            td(Int32, (r,)),
            td(Int32, (r,)),
            td(Int32, (r, kb)),
            td(Int32, (r,)),
            td(cutlass.BFloat16, (r, h, 192)),
            td(cutlass.Uint8, (r, h, 256)),
            td(cutlass.Uint8, (cute.sym_int(), 256)),
        ]
        return cute.compile(
            SelectedPages(),
            *args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 2",
        )
