#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

// Exact top-128 block selection, one warp per row, no block barriers. Output: ascending block
// IDs by (rank desc, block ID asc), padded with -1 when the row has at most 128 blocks.
//
// 1. Streaming read: lane l owns subgroups l, l+32, ... of S blocks (S = 8/16/32, at most
//    MAXSUB subgroups per row). It stores each subgroup max in shared memory and keeps its
//    own four largest maxima.
// 2. L = min over lanes of each lane's 4th largest subgroup max. 32 lanes x 4 subgroups each
//    hold a rank >= L, so the 128th largest rank is >= L: every selected block has rank >= L
//    and lies in a subgroup whose max is >= L.
// 3. Those subgroups are listed in ascending order; their ranks >= L are compacted in ascending
//    ID order (ballot prefix) into shared memory as (rank << 16 | id).
// 4. tau = 128th largest rank among them (16-step bitwise search, warp REDUX per step). One
//    ordered pass writes ranks > tau and the first (smallest-ID) ties at tau straight to `out`.
// A row with more than CAP candidates runs steps 4 over the whole row from global memory.
namespace warp_select {
constexpr unsigned FULL = 0xffffffffu;
constexpr int MAXSUB = 2048, CAP = 1024;

__device__ __forceinline__ unsigned max_u16x2(unsigned a, unsigned b) {
    unsigned r;
    asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ unsigned max4(uint4 x) {
    return max_u16x2(max_u16x2(x.x, x.y), max_u16x2(x.z, x.w));
}
__device__ __forceinline__ unsigned lt_mask() {
    unsigned m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

struct Warp {
    unsigned short sub[MAXSUB];  // subgroup maxima, then the ascending candidate-subgroup list
    unsigned cand[CAP];
};

template <int Q>
__device__ __forceinline__ void stream(const uint4 *r4, const unsigned short *r, int blocks, int nsub,
                                       unsigned short *sub, unsigned (&top)[4]) {
    constexpr int S = 8 * Q;
    int lane = threadIdx.x & 31;
    auto insert = [&](unsigned x) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            unsigned a = max(top[i], x);
            x = min(top[i], x);
            top[i] = a;
        }
        top[3] = max(top[3], x);
    };
    auto finish = [&](int g, const uint4 (&x)[Q]) {
        unsigned m = max4(x[0]);
#pragma unroll
        for (int q = 1; q < Q; ++q)
            m = max_u16x2(m, max4(x[q]));
        m = max(m & 0xffffu, m >> 16);
        if (g * S + S > blocks) {  // partial last subgroup: mask the tail
            m = 0;
            for (int i = g * S; i < blocks; ++i)
                m = max(m, unsigned(r[i]));
        }
        sub[g] = (unsigned short)m;
        insert(m);
    };
    constexpr int U = Q == 1 ? 8 : Q == 2 ? 4 : 2;  // subgroups per lane per batch: 8 uint4 in flight
    for (int g0 = lane; g0 < nsub; g0 += 32 * U) {
        uint4 x[U][Q];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int g = g0 + 32 * u;
#pragma unroll
            for (int q = 0; q < Q; ++q)
                x[u][q] = g < nsub ? __ldg(r4 + g * Q + q) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (g0 + 32 * u < nsub)
                finish(g0 + 32 * u, x[u]);
    }
}

// Writes the selection given tau and the number of ties to keep; `value(i)`/`ident(i)` read
// item i (in ascending ID order) of n items.
template <class Value, class Ident>
__device__ __forceinline__ void emit(int n, unsigned tau, unsigned need, Value value, Ident ident, int *out) {
    int lane = threadIdx.x & 31;
    unsigned seen = 0, pos = 0;
    for (int i0 = 0; i0 < n; i0 += 32) {
        int i = i0 + lane;
        unsigned v = i < n ? value(i) : 0u;
        bool ok = i < n, gt = ok && v > tau, eq = ok && v == tau;
        unsigned be = __ballot_sync(FULL, eq);
        bool sel = gt || (eq && seen + __popc(be & lt_mask()) < need);
        unsigned bs = __ballot_sync(FULL, sel);
        if (sel)
            out[pos + __popc(bs & lt_mask())] = ident(i);
        pos += __popc(bs);
        seen += __popc(be);
    }
}

// tau = largest t with count(value >= t) >= 128 (all 16 bits); also returns count(value > tau).
template <class Value>
__device__ __forceinline__ unsigned search(int n, Value value, unsigned &gt) {
    int lane = threadIdx.x & 31;
    unsigned tau = 0;
    for (int b = 15; b >= 0; --b) {
        unsigned trial = tau | (1u << b), c = 0;
        for (int i = lane; i < n; i += 32)
            c += value(i) >= trial;
        if (__reduce_add_sync(FULL, c) >= 128)
            tau = trial;
    }
    unsigned c = 0;
    for (int i = lane; i < n; i += 32)
        c += value(i) > tau;
    gt = __reduce_add_sync(FULL, c);
    return tau;
}

__device__ __forceinline__ void select_row(Warp &w, const unsigned short *ranks, const int *ends, int *out,
                                           int stride, int row) {
    int lane = threadIdx.x & 31;
    int blocks = (ends[row] + 15) / 16;
    out += row * 128;
    if (blocks <= 128) {
        for (int i = lane; i < 128; i += 32)
            out[i] = i < blocks ? i : -1;
        return;
    }
    const unsigned short *r = ranks + size_t(row) * stride;
    const uint4 *r4 = reinterpret_cast<const uint4 *>(r);
    const int S = blocks <= 8 * MAXSUB ? 8 : blocks <= 16 * MAXSUB ? 16 : 32;
    const int nsub = (blocks + S - 1) / S;
    unsigned top[4] = {0, 0, 0, 0};
    if (S == 8)
        stream<1>(r4, r, blocks, nsub, w.sub, top);
    else if (S == 16)
        stream<2>(r4, r, blocks, nsub, w.sub, top);
    else
        stream<4>(r4, r, blocks, nsub, w.sub, top);
    const unsigned L = __reduce_min_sync(FULL, top[3]);
    __syncwarp();
#if defined(MERGE_STOP) && MERGE_STOP == 1  // ladder: streaming pass only
    if (lane == 0)
        out[0] = int(L);
    return;
#endif

    // Ascending list of subgroups with max >= L, compacted in place (writes never pass reads).
    int ncg = 0;
    for (int g0 = 0; g0 < nsub; g0 += 32) {
        int g = g0 + lane;
        bool p = g < nsub && w.sub[g] >= L;
        unsigned b = __ballot_sync(FULL, p);
        if (p)
            w.sub[ncg + __popc(b & lt_mask())] = (unsigned short)g;
        ncg += __popc(b);
        __syncwarp();
    }

    // Candidates in ascending ID order: lane j handles listed subgroup j (S blocks).
    int n = 0;
    auto collect = [&](auto qc) {
        constexpr int Q = decltype(qc)::value, Sc = 8 * Q;
        for (int j0 = 0; j0 < ncg; j0 += 32) {
            int j = j0 + lane;
            unsigned w4[2 * Q][2];
            int base = 0;
            unsigned bits = 0;
            if (j < ncg) {
                int g = w.sub[j];
                base = g * Sc;
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    uint4 x = __ldg(r4 + g * Q + q);
                    w4[2 * q][0] = x.x, w4[2 * q][1] = x.y, w4[2 * q + 1][0] = x.z, w4[2 * q + 1][1] = x.w;
                }
#pragma unroll
                for (int e = 0; e < Sc; ++e) {
                    unsigned v = (w4[e >> 2][(e >> 1) & 1] >> (16 * (e & 1))) & 0xffffu;
                    bits |= unsigned(v >= L && base + e < blocks) << e;
                }
            }
            unsigned c = __popc(bits), incl = c;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                unsigned v = __shfl_up_sync(FULL, incl, d);
                if (lane >= d)
                    incl += v;
            }
            unsigned off = n + incl - c;
#pragma unroll
            for (int e = 0; e < Sc; ++e)
                if (bits >> e & 1) {
                    if (off < CAP)
                        w.cand[off] = ((w4[e >> 2][(e >> 1) & 1] >> (16 * (e & 1))) & 0xffffu) << 16 |
                                      unsigned(base + e);
                    ++off;
                }
            n += __shfl_sync(FULL, incl, 31);
        }
    };
    if (S == 8)
        collect(std::integral_constant<int, 1>{});
    else if (S == 16)
        collect(std::integral_constant<int, 2>{});
    else
        collect(std::integral_constant<int, 4>{});
    __syncwarp();
#if defined(MERGE_STOP) && MERGE_STOP == 2  // ladder: through candidate collection
    if (lane == 0)
        out[0] = n;
    return;
#endif

    unsigned gt;
    if (n <= CAP) {
        auto value = [&](int i) { return w.cand[i] >> 16; };
        unsigned tau = search(n, value, gt);
        emit(n, tau, 128 - gt, value, [&](int i) { return int(w.cand[i] & 0xffffu); }, out);
    } else {
        auto value = [&](int i) { return unsigned(r[i]); };
        unsigned tau = search(blocks, value, gt);
        emit(blocks, tau, 128 - gt, value, [&](int i) { return i; }, out);
    }
}
}  // namespace warp_select
