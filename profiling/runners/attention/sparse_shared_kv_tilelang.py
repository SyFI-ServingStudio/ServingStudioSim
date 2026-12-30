"""Row-outer sparse FP8 MLA baseline using TileLang's online-softmax algorithm.

Adapted geometry from tile-ai/tilelang examples/deepseek_v32/sparse_mla_fwd_fp8.py
(blob 91e82c10e94da28fb0568279fcdea8b0cd3a4788; MIT). Gather block IDs through
request page tables and use the shared K vector's suffix as V. No token index
expansion, dtype casts or page packing occur outside the measured call.
"""

import functools

import tilelang
import tilelang.language as T


@functools.cache
def compile_kernel(heads, d, v, page, width):
    R, N, A, C = (T.dynamic(n) for n in ["R", "N", "A", "C"])
    h, b = min(heads, 64), 64
    f8 = "float8_e4m3"
    scale = 1.4426950408889634 / d**0.5

    @T.prim_func
    def kernel(
        Q: T.Tensor((R, heads, d), f8),
        KV: T.Tensor((N, d), f8),
        Blocks: T.Tensor((R, width), "int32"),
        Table: T.Tensor((A, C), "int32"),
        Req: T.Tensor((R,), "int32"),
        Pos: T.Tensor((R,), "int32"),
        Output: T.Tensor((R, heads, v), "bfloat16"),
    ):
        with T.Kernel(R, heads // h, threads=128) as (row, hg):
            qs = T.alloc_shared((h, d), f8)
            ks = T.alloc_shared((b, d), f8)
            vs = T.alloc_shared((v, b), f8)
            ps = T.alloc_shared((h, b), f8)
            scores = T.alloc_fragment((h, b), "float32")
            acc = T.alloc_fragment((h, v), "float32")
            maximum = T.alloc_fragment((h,), "float32")
            old = T.alloc_fragment((h,), "float32")
            alpha = T.alloc_fragment((h,), "float32")
            denom = T.alloc_fragment((h,), "float32")
            delta = T.alloc_fragment((h,), "float32")
            T.copy(Q[row, hg * h : (hg + 1) * h, :], qs)
            T.clear(acc)
            T.clear(denom)
            T.fill(maximum, -1.0e30)
            for tile in T.Pipelined(T.ceildiv(width * page, b), num_stages=2):
                for t, j in T.Parallel(b, d):
                    slot = tile * b + t
                    block = Blocks[row, T.min(slot // page, width - 1)]
                    phys = Table[Req[row], T.max(block, 0)]
                    ks[t, j] = KV[phys * page + slot % page, j]
                for j, t in T.Parallel(v, b):
                    vs[j, t] = ks[t, d - v + j]
                T.clear(scores)
                T.gemm(qs, ks, scores, transpose_B=True)
                for i, t in T.Parallel(h, b):
                    slot = tile * b + t
                    block = Blocks[row, T.min(slot // page, width - 1)]
                    valid = (
                        (slot < width * page)
                        & (block >= 0)
                        & (block * page + slot % page <= Pos[row])
                    )
                    scores[i, t] = T.if_then_else(valid, scores[i, t], -T.infinity("float32"))
                T.copy(maximum, old)
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(h):
                    alpha[i] = T.exp2((old[i] - maximum[i]) * scale)
                for i, t in T.Parallel(h, b):
                    scores[i, t] = T.exp2((scores[i, t] - maximum[i]) * scale)
                T.reduce_sum(scores, delta, dim=1)
                for i in T.Parallel(h):
                    denom[i] = denom[i] * alpha[i] + delta[i]
                for i, j in T.Parallel(h, v):
                    acc[i, j] *= alpha[i]
                T.copy(scores, ps)
                T.gemm(ps, vs, acc, transpose_B=True)
            for i, j in T.Parallel(h, v):
                acc[i, j] /= T.max(denom[i], 1e-30)
            T.copy(acc, Output[row, hg * h : (hg + 1) * h, :])

    return tilelang.compile(
        kernel,
        pass_configs={
            "tl.disable_tma_lower": True,
            "tl.disable_warp_specialized": True,
            "tl.enable_fast_math": True,
        },
    )
