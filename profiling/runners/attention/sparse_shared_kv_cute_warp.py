"""Two-page warp FP8 attention on Blackwell, for H16, Dqk=256, Dv=192.

A CTA's four warps each gather eight tokens and compute QK with native
m16n8k32 MMA. The warps exchange K's trailing 192 channels in shared
memory; transposed LDSM supplies the V operand without a second global
read. A second kernel reduces stable-softmax statistics and numerators.
All workspace is allocated before returning the timed launch closure.
"""

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def mma(a, b, c, *, loc=None, ip=None):
    ty = Float32.mlir_type
    val = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 4),
        [x.ir_value(loc=loc, ip=ip) for x in (*a, *b, *c)],
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(ty, val, [j], loc=loc, ip=ip)) for j in range(4))


@dsl_user_op
def reg_op(instruction, constraints, args, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [x.ir_value(loc=loc, ip=ip) for x in args],
            instruction,
            constraints,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def cvt2(x, y):
    return reg_op(
        "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h,$2,$1; mov.b32 $0,{h,0}; }", "=r,f,f", (x, y)
    )


@dsl_user_op
def ld4(ptr, *, loc=None, ip=None):
    ty = Int32.mlir_type
    v = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 4),
        [ptr.toint().ir_value()],
        "ld.global.v4.b32 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(ty, v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ldt(ptr, *, loc=None, ip=None):
    ty = Int32.mlir_type
    v = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 4),
        [ptr.toint().ir_value()],
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(ty, v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def unpack(x, *, loc=None, ip=None):
    ty = Float32.mlir_type
    v = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 2),
        [x.ir_value()],
        "{ .reg .b16 a,b; mov.b32 {a,b},$2; mov.b32 $0,{0,a};mov.b32 $1,{0,b}; }",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(ty, v, [i], loc=loc, ip=ip)) for i in range(2))


@cute.jit
def pack(a, b):
    return reg_op("cvt.rn.bf16x2.f32 $0,$2,$1;", "=r,f,f", (a, b))


class Decode:
    def __init__(self, R, K):
        self.R = R
        self.K = K
        self.S = (K + 1) // 2

    @cute.kernel
    def warp(
        self,
        Q: cute.Tensor,
        KV: cute.Tensor,
        B: cute.Tensor,
        T: cute.Tensor,
        REQ: cute.Tensor,
        POS: cute.Tensor,
        Y: cute.Tensor,
        M: cute.Tensor,
        N: cute.Tensor,
    ):
        sp, row, _ = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        w = t // 32
        lane = t % 32
        g = lane // 4
        c = lane % 4
        # V layout: 16-channel group / token / packed 4-byte word.
        smem = cutlass.utils.SmemAllocator()
        v = smem.allocate_tensor(
            Int32, cute.make_layout((12, 32, 4), stride=(128, 4, 1)), byte_alignment=16
        )
        pp = smem.allocate_tensor(
            Int32, cute.make_layout((16, 8), stride=(8, 1)), byte_alignment=16
        )
        stat = smem.allocate_tensor(
            Float32, cute.make_layout((2, 4, 16), stride=(64, 16, 1)), byte_alignment=16
        )
        pos = POS[row]
        bid = Int32(-1)
        if sp * 2 + w // 2 < self.K:
            bid = B[row, sp * 2 + w // 2]
        ph = T[REQ[row], max(bid, 0)]
        tok = cutlass.Int64(ph) * 16 + w % 2 * 8 + g
        s = (Float32(0.0),) * 4
        for k in cutlass.range_constexpr(8):
            a = (
                Q[row, g, k * 8 + c],
                Q[row, g + 8, k * 8 + c],
                Q[row, g, k * 8 + c + 4],
                Q[row, g + 8, k * 8 + c + 4],
            )
            x = KV[tok, k * 8 + c]
            y = KV[tok, k * 8 + c + 4]
            s = mma(a, (x, y), s)
            if cutlass.const_expr(k >= 2):
                v[k * 2 - 4, w * 8 + g, c] = x
                v[k * 2 - 3, w * 8 + g, c] = y
        # Compute each of the 16 heads' maxima over all 32 logical tokens.
        sc = cute.make_rmem_tensor(4, Float32)
        for h in cutlass.range_constexpr(2):
            m = Float32(-1.0e30)
            for i in cutlass.range_constexpr(2):
                z = s[h * 2 + i] * (1.4426950408889634 / 16.0)
                if bid < 0 or bid * 16 + (w % 2) * 8 + c * 2 + i > pos:
                    z = Float32(-float("inf"))
                sc[h * 2 + i] = z
                m = cute.arch.fmax(m, z)
            for j in cutlass.range_constexpr(2):
                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, 1 << j))
            if c == 0:
                stat[0, w, g + 8 * h] = m
        cute.arch.sync_threads()
        for h in cutlass.range_constexpr(2):
            m = stat[0, 0, g + h * 8]
            for j in cutlass.range_constexpr(3):
                m = cute.arch.fmax(m, stat[0, j + 1, g + h * 8])
            x = cute.arch.exp2(sc[h * 2] - m)
            y = cute.arch.exp2(sc[h * 2 + 1] - m)
            den = x + y
            p = cvt2(x, y)
            p = p | (cute.arch.shuffle_sync_bfly(p, 1) << 16)
            if c % 2 == 0:
                pp[g + h * 8, w * 2 + c // 2] = p
            for j in cutlass.range_constexpr(2):
                den += cute.arch.shuffle_sync_bfly(den, 1 << j)
            if c == 0:
                stat[1, w, g + 8 * h] = den
                if w == 0:
                    M[row, g + 8 * h, sp] = m
        cute.arch.sync_threads()
        if t < 16:
            N[row, t, sp] = stat[1, 0, t] + stat[1, 1, t] + stat[1, 2, t] + stat[1, 3, t]
        # Exchange probability fragments across warps before PV.
        a = (pp[g, c], pp[g + 8, c], pp[g, c + 4], pp[g + 8, c + 4])
        for d in cutlass.range_constexpr(3):
            k = w + d * 4
            ptr = v.iterator + cute.crd2idx((k, lane, 0), v.layout)
            b = ldt(ptr)
            for j in cutlass.range_constexpr(2):
                o = mma(a, (b[j], b[j + 2]), (Float32(0.0),) * 4)
                for i in cutlass.range_constexpr(2):
                    Y[row, g + i * 8, sp, k * 8 + j * 4 + c] = pack(o[i * 2], o[i * 2 + 1])

    @cute.kernel
    def reduce(self, Y: cute.Tensor, M: cute.Tensor, N: cute.Tensor, out: cute.Tensor):
        dc, h, r = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        lane = t % 32
        g = lane // 4
        c = lane % 4
        tiles = cutlass.const_expr(1 if self.R <= 9 else 6)
        tile = dc * tiles + t // 32
        # Each four-lane subgroup handles one split and 32 contiguous channels.
        mx = Float32(-1.0e30)
        for j in cutlass.range_constexpr((self.S + 7) // 8):
            sp = j * 8 + g
            if sp < self.S:
                mx = cute.arch.fmax(mx, M[r, h, sp])
        for j in cutlass.range_constexpr(3):
            mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 4 << j))
        den = Float32(0.0)
        vals = cute.make_rmem_tensor(8, Float32)
        vals.fill(0.0)
        for j in cutlass.range_constexpr((self.S + 7) // 8):
            sp = j * 8 + g
            if sp < self.S:
                w = cute.arch.exp2(M[r, h, sp] - mx)
                den += w * N[r, h, sp]
                ptr = Y.iterator + cute.crd2idx((r, h, sp, tile * 16 + c * 4), Y.layout)
                v = ld4(ptr)
                for i in cutlass.range_constexpr(4):
                    pair = unpack(v[i])
                    vals[i * 2] += w * pair[0]
                    vals[i * 2 + 1] += w * pair[1]
        for j in cutlass.range_constexpr(3):
            den += cute.arch.shuffle_sync_bfly(den, 4 << j)
            for i in cutlass.range_constexpr(8):
                vals[i] += cute.arch.shuffle_sync_bfly(vals[i], 4 << j)
        if g == 0:
            inv = 1.0 / cute.arch.fmax(den, Float32(1.0e-30))
            for i in cutlass.range_constexpr(4):
                out[r, h, tile * 16 + c * 4 + i] = pack(vals[2 * i] * inv, vals[2 * i + 1] * inv)

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        KV: cute.Tensor,
        B: cute.Tensor,
        T: cute.Tensor,
        REQ: cute.Tensor,
        POS: cute.Tensor,
        Y: cute.Tensor,
        M: cute.Tensor,
        N: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.warp(Q, KV, B, T, REQ, POS, Y, M, N).launch(
            grid=(self.S, self.R, 1), block=(128, 1, 1), stream=stream
        )
        self.reduce(Y, M, N, out).launch(
            grid=(6 if self.R <= 9 else 1, 16, self.R),
            block=(32 if self.R <= 9 else 192, 1, 1),
            stream=stream,
        )


def make_launch(args, page):
    """Build a same-stream decode; tuple matches sparse_shared_kv_inputs.make_inputs."""
    q, kv, b, table, req, pos, out = args
    r, h, d = q.shape
    k = b.shape[1]
    s = (k + 1) // 2
    if (page, h, d, out.shape[-1]) != (16, 16, 256, 192) or not 1 <= k <= 128:
        raise ValueError("H16 warp decode requires a 16-token page, QK256/V192 and 1..128 pages")
    if q.dtype != torch.float8_e4m3fn or kv.dtype != q.dtype or out.dtype != torch.bfloat16:
        raise ValueError("H16 warp decode requires E4M3FN Q/KV and BF16 output")
    y = torch.empty((r, h, s, 96), device=q.device, dtype=torch.int32)
    m = torch.empty((r, h, s), device=q.device, dtype=torch.float32)
    n = torch.empty_like(m)
    tensors = [
        from_dlpack(x, assumed_align=4)
        for x in (
            q.view(torch.int32),
            kv.view(torch.int32),
            b,
            table,
            req,
            pos,
            y,
            m,
            n,
            out.view(torch.int32),
        )
    ]
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    f = cute.compile(Decode(r, k), *tensors, stream)

    def launch():
        f(*tensors, cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream))
        return out

    return launch
