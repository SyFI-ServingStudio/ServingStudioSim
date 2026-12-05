#pragma once
#include <cuda_runtime.h>

namespace block_indexer {
constexpr unsigned FULL = 0xffffffffu;

// Each thread owns contiguous groups of 32 block IDs. The eight rounds
// discard two score bits each, and leave the exact tie mask in registers.
template <int T, int Items, bool Trace = false>
__device__ __forceinline__ void select_planes(const uint4 *input, const int *ends, int *out, int stride,
                                              unsigned long long *stamps, int row) {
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
    input += size_t(row) * ((stride + 31) / 32) * 4;
    unsigned planes[Items][16], active[Items], better[Items];
    unsigned long long ts[5];
    if constexpr (Trace)
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts[0]));
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int group = t * Items + i;
        int live = min(32, max(0, blocks - group * 32));
        active[i] = live == 32 ? FULL : (1u << live) - 1;
        better[i] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 x = live ? input[4 * group + j] : make_uint4(0, 0, 0, 0);
            planes[i][4 * j] = x.x;
            planes[i][4 * j + 1] = x.y;
            planes[i][4 * j + 2] = x.z;
            planes[i][4 * j + 3] = x.w;
        }
    }
    if constexpr (Trace)
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts[1]));
    unsigned rank = 128;
#pragma unroll
    for (int bit = 14; bit >= 0; bit -= 2) {
        unsigned counts = 0, count1 = 0;
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            unsigned x = planes[i][bit + 1], y = planes[i][bit], hi = active[i] & x;
            counts += (__popc(hi & y) << 16) + __popc(hi & ~y);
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
        // All threads read the prior digit before warp zero can publish the
        // next digit (the next round's first block barrier is sufficient).
    }
    if constexpr (Trace)
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts[2]));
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
    if constexpr (Trace)
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts[3]));
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        unsigned ties = active[i];
        if (remaining < __popc(ties)) {
            unsigned kept = 0;
            for (int j = 0; j < remaining; ++j) {
                unsigned l = ties & -ties;
                kept |= l;
                ties ^= l;
            }
            ties = kept;
        }
        remaining -= __popc(ties);
        unsigned mask = better[i] | ties;
        while (mask) {
            out[pos++] = (t * Items + i) * 32 + __ffs(mask) - 1;
            mask &= mask - 1;
        }
    }
    if constexpr (Trace) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts[4]));
        if (!lane)
            for (int i = 0; i < 5; ++i)
                stamps[(row * W + w) * 5 + i] = ts[i];
    }
}

} // namespace block_indexer
