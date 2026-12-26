#pragma once
// Exact top-128 selection over 32-bit block ranks stored as two 16-bit planes per row
// (high halves of all blocks, then low halves): the FP32 ranking of the official
// indexer (use_fp16_score=False). Output: ascending block IDs by (rank desc, block ID
// asc), padded with -1 when the row has at most 128 blocks. Adapted from
// the M4 study's MXFP4 dense/warp selectors (16-bit ranks; archived with minimax-m4).
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace q4_select {
constexpr unsigned FULL = 0xffffffffu;

// ---------------------------------------------------------------------------------------
// One CTA per row. Each thread owns contiguous groups of 32 block IDs as bit planes. Eight
// radix rounds of two bits run over the high plane, then eight over the low plane with the
// surviving tie mask: 32 bits in all, leaving the exact tie mask in registers.
template <int T, int Items>
__device__ __forceinline__ void select_planes(const uint4 *input, const int *ends, int *out, int groups, int row) {
    constexpr int W = T / 32;
    __shared__ unsigned a[W], b[W], digit, kth, warp_eq[32], warp_base[32];
    int t = threadIdx.x, lane = t % 32, w = t / 32;
    int blocks = (ends[row] + 15) / 16;
    out += row * 128;
    if (blocks <= 128) {
        if (t < 128)
            out[t] = t < blocks ? t : -1;
        return;
    }
    // Row: high plane (groups * 4 uint4), then low plane.
    const uint4 *hi = input + size_t(row) * groups * 8, *lo = hi + size_t(groups) * 4;
    unsigned planes[Items][16], active[Items], better[Items];
    const auto load = [&](const uint4 *src) {
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            int group = t * Items + i;
            int live = min(32, max(0, blocks - group * 32));
            unsigned words[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 x = live ? src[4 * group + j] : make_uint4(0, 0, 0, 0);
                words[4 * j] = x.x;
                words[4 * j + 1] = x.y;
                words[4 * j + 2] = x.z;
                words[4 * j + 3] = x.w;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                planes[i][2 * j] = __byte_perm(words[j], words[j + 8], 0x5410);
                planes[i][2 * j + 1] = __byte_perm(words[j], words[j + 8], 0x7632);
            }
#pragma unroll
            for (int k = 1; k <= 8; k *= 2) {
                unsigned mask = k == 1 ? 0x55555555u : k == 2 ? 0x33333333u : k == 4 ? 0x0f0f0f0fu : 0x00ff00ffu;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if (!(j & k)) {
                        unsigned swap = ((planes[i][j] >> k) ^ planes[i][j + k]) & mask;
                        planes[i][j] ^= swap << k;
                        planes[i][j + k] ^= swap;
                    }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int live = min(32, max(0, blocks - (t * Items + i) * 32));
        active[i] = live == 32 ? FULL : (1u << live) - 1;
        better[i] = 0;
    }
    unsigned rank = 128;
    const auto rounds = [&]() {
#pragma unroll
        for (int bit = 14; bit >= 0; bit -= 2) {
            unsigned counts = 0, count1 = 0;
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                unsigned x = planes[i][bit + 1], y = planes[i][bit], h = active[i] & x;
                counts += (__popc(h & y) << 16) + __popc(h & ~y);
                count1 += __popc(active[i] & ~x & y);
            }
            counts = __reduce_add_sync(FULL, counts);
            count1 = __reduce_add_sync(FULL, count1);
            if (!lane) {
                a[w] = counts;
                b[w] = count1;
            }
            __syncthreads();
            if (!w) {
                unsigned v = lane < W ? a[lane] : 0, n1 = lane < W ? b[lane] : 0;
                unsigned n3 = __reduce_add_sync(FULL, v >> 16);
                unsigned n2 = __reduce_add_sync(FULL, v & 65535);
                n1 = __reduce_add_sync(FULL, n1);
                unsigned d = rank <= n3 ? 3 : rank <= n3 + n2 ? 2 : rank <= n3 + n2 + n1 ? 1 : 0;
                if (!lane) {
                    digit = d;
                    kth = rank - (d < 3 ? n3 : 0) - (d < 2 ? n2 : 0) - (d < 1 ? n1 : 0);
                }
            }
            __syncthreads();
            unsigned d = digit;
            rank = kth;
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                unsigned x = planes[i][bit + 1], y = planes[i][bit];
                unsigned gt = d == 0 ? (x | y) : d == 1 ? x : d == 2 ? (x & y) : 0;
                better[i] |= active[i] & gt;
                active[i] &= (d & 2 ? x : ~x) & (d & 1 ? y : ~y);
            }
        }
    };
    load(hi);
    rounds();
    // Ties on the high half: `rank` of them are still to take. When they are few, rank them
    // by (low half desc, block ID asc) directly instead of eight more radix rounds.
    constexpr int kTieCap = 256;
    __shared__ unsigned tie_value[kTieCap], tie_keep[kTieCap / 32], ties_total, warp_ties[W];
    int mine = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i)
        mine += __popc(active[i]);
    int incl = mine;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        int p = __shfl_up_sync(FULL, incl, s);
        if (lane >= s)
            incl += p;
    }
    if (lane == 31)
        warp_ties[w] = incl;
    __syncthreads();
    if (!w) {
        int x = lane < W ? warp_ties[lane] : 0, e = x;
#pragma unroll
        for (int s = 1; s < 32; s *= 2) {
            int p = __shfl_up_sync(FULL, e, s);
            if (lane >= s)
                e += p;
        }
        if (lane < W)
            warp_ties[lane] = e - x;
        if (lane == 31)
            ties_total = e;
    }
    __syncthreads();
    int total = ties_total;
    if (total == int(rank)) {
        // Every tie is taken: the low halves cannot change the set.
    } else if (total <= kTieCap) {
        load(lo);
        int slot = warp_ties[w] + incl - mine;
        if (t < kTieCap / 32)
            tie_keep[t] = 0;
        // Slot order is block-ID order (threads own ascending groups, bits ascend).
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            for (unsigned m = active[i]; m; m &= m - 1) {
                int b = __ffs(m) - 1;
                unsigned v = 0;
#pragma unroll
                for (int k = 0; k < 16; ++k)
                    v |= ((planes[i][k] >> b) & 1u) << k;
                tie_value[slot++] = v;
            }
        }
        __syncthreads();
        for (int j = t; j < total; j += T) {
            unsigned v = tie_value[j];
            int before = 0;
            for (int k = 0; k < total; ++k) {
                unsigned u = tie_value[k];
                before += u > v || (u == v && k < j);
            }
            if (before < int(rank))
                atomicOr(&tie_keep[j / 32], 1u << (j % 32));
        }
        __syncthreads();
        slot = warp_ties[w] + incl - mine;
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            unsigned keep = 0;
            for (unsigned m = active[i]; m; m &= m - 1, ++slot)
                if (tie_keep[slot / 32] >> (slot % 32) & 1u)
                    keep |= m & -m;
            active[i] = keep;
        }
    } else {
        load(lo);
        rounds();
    }
    int eq = 0, gt = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        eq += __popc(active[i]);
        gt += __popc(better[i]);
    }
    int ein = eq, gin = gt;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        int pe = __shfl_up_sync(FULL, ein, s), pg = __shfl_up_sync(FULL, gin, s);
        if (lane >= s) {
            ein += pe;
            gin += pg;
        }
    }
    if (lane == 31) {
        a[w] = ein;
        b[w] = gin;
    }
    __syncthreads();
    if (!w) {
        int x = lane < W ? a[lane] : 0, y = lane < W ? b[lane] : 0;
        int e = x, g = y;
        for (int s = 1; s < 32; s *= 2) {
            int pe = __shfl_up_sync(FULL, e, s), pg = __shfl_up_sync(FULL, g, s);
            if (lane >= s) {
                e += pe;
                g += pg;
            }
        }
        warp_eq[lane] = e - x;
        warp_base[lane] = g - y;
    }
    __syncthreads();
    int prior = warp_eq[w] + ein - eq, remaining = max(0, int(rank) - prior);
    int pos = warp_base[w] + gin - gt + min(prior, int(rank));
    // Each source group publishes an exclusive output offset and a bit mask; the 128
    // output lanes invert those offsets in a fixed-depth search.
    constexpr int Groups = T * Items;
    __shared__ unsigned masks[Groups], bases[Groups];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        unsigned ties = active[i];
        int eq_count = __popc(ties);
        int take = min(remaining, eq_count);
        unsigned last = __fns(ties, 0, take);
        unsigned keep = take == 0 ? 0u : ties & ((2u << (last & 31)) - 1u);
        unsigned mask = better[i] | keep;
        int group = t * Items + i;
        bases[group] = pos;
        masks[group] = mask;
        pos += __popc(mask);
        remaining -= take;
    }
    __syncthreads();
    if (t < 128) {
        int group = 0;
#pragma unroll
        for (int step = Groups / 2; step; step /= 2) {
            int next = group + step;
            if (bases[next] <= t)
                group = next;
        }
        out[t] = group * 32 + __fns(masks[group], 0, t - bases[group] + 1);
    }
}

// ---------------------------------------------------------------------------------------
// One warp per row, no block barriers (long rows of large prefill chunks).
// 1. Streaming read of the high plane: lane l owns subgroups l, l+32, ... of S blocks; it
//    stores each subgroup's high-half max in shared memory and keeps its four largest.
// 2. L = min over lanes of each lane's 4th largest: at least 128 blocks have high half
//    >= L, so every selected block has high half >= L and lies in a subgroup whose max >= L.
// 3. Those blocks are compacted in ascending ID order with their full 32-bit rank.
// 4. tau = 128th largest full rank (32-step bitwise search); one ordered pass writes ranks
//    > tau and the first (smallest-ID) ties at tau. A row with more than CAP candidates
//    runs step 4 over the whole row from global memory.
constexpr int MAXSUB = 2048, CAP = 1024;

__device__ __forceinline__ unsigned max_u16x2(unsigned a, unsigned b) {
    unsigned r;
    asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ unsigned max4(uint4 x) { return max_u16x2(max_u16x2(x.x, x.y), max_u16x2(x.z, x.w)); }
__device__ __forceinline__ unsigned lt_mask() {
    unsigned m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

struct Warp {
    unsigned short sub[MAXSUB];  // subgroup maxima, then the ascending candidate-subgroup list
    unsigned value[CAP];
    unsigned short id[CAP];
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
    constexpr int U = Q == 1 ? 8 : Q == 2 ? 4 : 2;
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

// tau = largest t with count(value >= t) >= 128 (all 32 bits); also returns count(value > tau).
template <class Value>
__device__ __forceinline__ unsigned search(int n, Value value, unsigned &gt) {
    int lane = threadIdx.x & 31;
    unsigned tau = 0;
    for (int b = 31; b >= 0; --b) {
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

__device__ __forceinline__ void select_row(Warp &w, const unsigned short *ranks, const int *ends, int *out, int groups,
                                           int row) {
    int lane = threadIdx.x & 31;
    int blocks = (ends[row] + 15) / 16;
    out += row * 128;
    if (blocks <= 128) {
        for (int i = lane; i < 128; i += 32)
            out[i] = i < blocks ? i : -1;
        return;
    }
    const unsigned short *r = ranks + size_t(row) * groups * 64, *rl = r + size_t(groups) * 32;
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

    int ncg = 0;
    for (int g0 = 0; g0 < nsub; g0 += 32) {
        int g = g0 + lane;
        bool p = g < nsub && w.sub[g] >= L;
        unsigned bl = __ballot_sync(FULL, p);
        if (p)
            w.sub[ncg + __popc(bl & lt_mask())] = (unsigned short)g;
        ncg += __popc(bl);
        __syncwarp();
    }

    // Candidates (high half >= L) in ascending ID order: lane j handles listed subgroup j.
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
                    if (off < CAP) {
                        unsigned h = (w4[e >> 2][(e >> 1) & 1] >> (16 * (e & 1))) & 0xffffu;
                        w.value[off] = h << 16 | unsigned(__ldg(rl + base + e));
                        w.id[off] = (unsigned short)(base + e);
                    }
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

    unsigned gt;
    if (n <= CAP) {
        auto value = [&](int i) { return w.value[i]; };
        unsigned tau = search(n, value, gt);
        emit(n, tau, 128 - gt, value, [&](int i) { return int(w.id[i]); }, out);
    } else {
        auto value = [&](int i) { return unsigned(__ldg(r + i)) << 16 | unsigned(__ldg(rl + i)); };
        unsigned tau = search(blocks, value, gt);
        emit(blocks, tau, 128 - gt, value, [&](int i) { return i; }, out);
    }
}
}  // namespace q4_select
