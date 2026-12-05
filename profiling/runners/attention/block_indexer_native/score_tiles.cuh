#pragma once
#include "mma.cuh"
#include <cuda.h>

namespace block_indexer {
__device__ void init_bar(unsigned long long *b, int count = 1) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(shared_addr(b)), "r"(count));
}
__device__ void wait_bar(unsigned long long *b, int phase) {
    asm volatile("{ .reg .pred p; L%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;"
                 "@!p bra L%=; }" ::"r"(shared_addr(b)),
                 "r"(phase)
                 : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ void commit_bar(unsigned long long *b) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(shared_addr(b))
                 : "memory");
}
__device__ void bulk_tile(char *dst, const CUtensorMap *m, int row, unsigned long long *b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{0,%2}],[%3];" ::"r"(shared_addr(dst)),
                 "l"(m), "r"(row), "r"(shared_addr(b))
                 : "memory");
}
__device__ void expect(unsigned long long *b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(shared_addr(b)),
                 "r"(bytes)
                 : "memory");
}
__device__ void tload(unsigned addr, float (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                   "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                   "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
                 : "r"(addr));
}
__device__ void pin(float (&v)[16]) {
    asm volatile(""
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]),
                   "+f"(v[7]), "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]), "+f"(v[12]),
                   "+f"(v[13]), "+f"(v[14]), "+f"(v[15]));
}
struct ScoreArgs {
    const char *cache;
    const unsigned *qs;
    const int *table, *ends;

    int batch, stride, table_stride;
    unsigned long long *trace;
    unsigned *planes;
};
template <int R, int KStages, int DStages> __host__ __device__ constexpr int tensor_columns() {
    constexpr int used = DStages * (16 * R) + KStages * 4 + ((16 * R + 127) / 128) * 4;
    return used <= 64 ? 64 : used <= 128 ? 128 : used <= 256 ? 256 : 512;
}

template <int Columns> __device__ void allocate_tensor(unsigned &address) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;" ::"r"(shared_addr(&address)),
        "n"(Columns));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}

template <int Columns> __device__ void free_tensor(unsigned address) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" ::"r"(address), "n"(Columns));
}

__device__ void invalidate_barrier(unsigned long long *barrier) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(shared_addr(barrier)) : "memory");
}

template <int R, int Groups, int KStages, int DStages, int Stage, bool Trace = false,
          bool Persistent = false>
__device__ __forceinline__ void stream_scores(const ScoreArgs &p, const CUtensorMap &kmap,
                                              const CUtensorMap &qmap, int req,
                                              unsigned persistent_tm = 0) {
    constexpr int N = 16 * R;
    constexpr int Columns = tensor_columns<R, KStages, DStages>();
    constexpr int SF = DStages * N, SFQ = SF + KStages * 4;
    constexpr int PerGroup = (R + Groups - 1) / Groups;
    // A full set of three-row groups needs no per-row tail predicate. Removing
    // these predicates lets the nine-row scorer keep two CTAs resident per SM.
    constexpr bool FullGroups = R % Groups == 0;
    extern __shared__ __align__(1024) char key_storage[];
    char (*k_tile)[8192] = reinterpret_cast<char (*)[8192]>(key_storage);
    __shared__ __align__(1024) char q_tile[N * 64];
    __shared__ __align__(16) uint4 k_sf[KStages][32];
    __shared__ __align__(16) unsigned q_sf[((N + 127) / 128) * 128];
    __shared__ unsigned long long q_ready, k_ready[KStages], k_free[KStages], d_ready[DStages],
        d_free[DStages];
    __shared__ unsigned allocated_tm;
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int end = p.ends[req * R + R - 1];
    int nt = (end + 511) / 512;
    int first = nt * blockIdx.x / gridDim.x, last = nt * (blockIdx.x + 1) / gridDim.x;
    if (end <= 2048 || first == last)
        return;
    unsigned long long stamps[5] = {};
    if constexpr (Trace)
        stamps[0] = timer();
    if (!t) {
        asm volatile("prefetch.tensormap [%0];" ::"l"(&kmap));
        asm volatile("prefetch.tensormap [%0];" ::"l"(&qmap));
        init_bar(&q_ready);
        for (int j = 0; j < KStages; ++j) {
            init_bar(k_ready + j, 2);
            init_bar(k_free + j);
        }
        for (int j = 0; j < DStages; ++j) {
            init_bar(d_ready + j);
            init_bar(d_free + j, Groups * 4);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        bulk_tile(q_tile, &qmap, req * N, &q_ready);
        expect(&q_ready, N * 64);
    }
    if (!Persistent && warp == 1)
        allocate_tensor<Columns>(allocated_tm);
    if (t < ((N + 127) / 128) * 128)
        q_sf[scale_index(t)] = t < N ? p.qs[req * N + t] : 0;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if constexpr (Trace)
        stamps[1] = timer();
    unsigned tm = Persistent ? persistent_tm : allocated_tm;
    if (warp == 0 || warp == 2) {
        const int *table = p.table + size_t(req) * p.table_stride;
        const int pages = (end / 4 + 63) / 64;
        // Read the whole ring's physical-page indices before following any
        // of its pointers. TMA and scale producers progress independently.
        for (int start = 0; start < last - first; start += KStages) {
            int logical = 2 * (first + start) + lane;
            int pg = lane < 2 * KStages && logical < min(pages, 2 * last) ? table[logical] : 0;
#pragma unroll
            for (int ks = 0; ks < KStages; ++ks) {
                int i = start + ks;
                if (i >= last - first)
                    break;
                int a = __shfl_sync(0xffffffff, pg, 2 * ks),
                    b = __shfl_sync(0xffffffff, pg, 2 * ks + 1);
                bool have_page = (first + i) * 2 < pages;
                bool second = (first + i) * 2 + 1 < pages;
                if (start)
                    wait_bar(k_free + ks, ((start / KStages) - 1) & 1);
                if (!warp) {
                    if (!lane) {
                        // A new local block can exist before its first four
                        // tokens have produced a key. TMA zero-fills the
                        // out-of-bounds tile without reading a physical page.
                        bulk_tile(k_tile[ks], &kmap, have_page ? a * 68 : -64, k_ready + ks);
                        bulk_tile(k_tile[ks] + 4096, &kmap, second ? b * 68 : -64, k_ready + ks);
                        expect(k_ready + ks, 8192);
                    }
                } else {
                    const unsigned *sa =
                        reinterpret_cast<const unsigned *>(p.cache + size_t(a) * 4352 + 4096);
                    const unsigned *sb =
                        reinterpret_cast<const unsigned *>(p.cache + size_t(b) * 4352 + 4096);
                    k_sf[ks][lane] = make_uint4(have_page ? sa[lane] : 0, have_page ? sa[lane + 32] : 0,
                                                second ? sb[lane] : 0, second ? sb[lane + 32] : 0);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (!lane)
                        asm volatile(
                            "mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(shared_addr(k_ready + ks))
                            : "memory");
                }
                if constexpr (Trace)
                    if (!i)
                        stamps[2] = timer();
            }
        }
    } else if (warp == 1 && !lane) {
        wait_bar(&q_ready, 0);
        for (int i = 0; i < N; i += 128)
            copy_scales(tm + SFQ + i / 32, q_sf + i);
        for (int i = 0; i < last - first; ++i) {
            int ks = i % KStages, ds = i % DStages;
            wait_bar(k_ready + ks, (i / KStages) & 1);
            if (i >= DStages)
                wait_bar(d_free + ds, ((i / DStages) - 1) & 1);
            if constexpr (Stage >= 1) {
                copy_scales(tm + SF + ks * 4, k_sf[ks]);
                auto a = matrix_desc(k_tile[ks]), b = matrix_desc(q_tile);
                // Repeated MMA in diagnostic builds measures the instruction rate
                // on identical operands. Half zero overwrites the accumulator.
                constexpr int Repeats = Stage == 7 ? 64 : Stage == 8 ? 128 : 1;
#pragma unroll 1
                for (int repeat = 0; repeat < Repeats; ++repeat) {
                    mma_scaled<N, 0>(tm + ds * N, a, b, tm + SF + ks * 4, tm + SFQ);
                    mma_scaled<N, 1>(tm + ds * N, a, b, tm + SF + ks * 4, tm + SFQ);
                }
            }
            commit_bar(k_free + ks);
            commit_bar(d_ready + ds);
            if constexpr (Trace)
                if (!i)
                    stamps[2] = timer();
        }
    } else if (warp >= 4) {
        int group = warp / 4 - 1, key_lane = t % 128;
        int ends[PerGroup];
#pragma unroll
        for (int j = 0; j < PerGroup; ++j)
            ends[j] =
                (FullGroups || group * PerGroup + j < R) ? p.ends[req * R + group * PerGroup + j] : 0;
        for (int i = 0; i < last - first; ++i) {
            int ds = i % DStages, key = (first + i) * 128 + key_lane;
            wait_bar(d_ready + ds, (i / DStages) & 1);
            if constexpr (Trace)
                if (!i)
                    stamps[2] = timer();
            if constexpr (Stage >= 2) {
                float acc[PerGroup][16];
#pragma unroll
                for (int j = 0; j < PerGroup; ++j) {
                    int r = group * PerGroup + j;
                    if (FullGroups || r < R)
                        tload(tm + ds * N + ((warp % 4) * 32u << 16) + r * 16, acc[j]);
                }
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
                for (int j = 0; j < PerGroup; ++j)
                    if (FullGroups || group * PerGroup + j < R)
                        pin(acc[j]);
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                if (!lane)
                    asm volatile(
                        "mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(shared_addr(d_free + ds))
                        : "memory");
#pragma unroll
                for (int j = 0; j < PerGroup; ++j) {
                    int r = group * PerGroup + j;
                    if (FullGroups || r < R) {
                        float mx = acc[j][0];
                        if constexpr (Stage >= 3) {
#pragma unroll
                            for (int h = 1; h < 16; ++h)
                                mx = fmaxf(mx, acc[j][h]);
                        }
                        int row_end = ends[j], block = key / 4, local = (row_end - 1) / 16;
                        mx = key < row_end / 4 ? mx : -CUDART_INF_F;
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
                        unsigned rank =
                            block > local ? 0 : (block == 0 || block == local ? 65535 : ordered(mx));
                        if constexpr (Stage >= 4) {
                            // The four lanes of a block already have its maximum. Each
                            // transposes a different four-bit portion across eight
                            // blocks. Four warps write distinct bytes of each bit mask.
                            unsigned x = (rank >> (4 * (lane % 4))) & 15;
#pragma unroll
                            for (int d = 1; d <= 4; d *= 2) {
                                unsigned y = __shfl_xor_sync(0xffffffff, x, 4 * d);
                                unsigned low = d == 1 ? 0x55 : d == 2 ? 0x33 : 0x0f;
                                x = ((lane / 4) & d) ? ((x & ~low) | ((y >> d) & low))
                                                     : ((x & low) | ((y & low) << d));
                            }
                            int bit = 4 * (lane % 4) + lane / 4, ng = (p.stride + 31) / 32;
                            auto bytes = reinterpret_cast<unsigned char *>(p.planes);
                            if (lane < 16)
                                bytes[((size_t(req * R + r) * ng + first + i) * 16 + bit) * 4 +
                                      warp % 4] = x;
                        } else if (lane % 4 == 0 && block < p.stride) {
                            reinterpret_cast<unsigned short *>(
                                p.planes)[size_t(req * R + r) * p.stride + block] = rank;
                        }
                    }
                }
            } else {
                if (!lane)
                    asm volatile(
                        "mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(shared_addr(d_free + ds))
                        : "memory");
            }
        }
    }
    if constexpr (Trace)
        stamps[3] = timer();
    __syncthreads();
    if (!Persistent && warp == 1)
        free_tensor<Columns>(tm);
    if constexpr (Persistent) {
        if (!t) {
            invalidate_barrier(&q_ready);
            for (int j = 0; j < KStages; ++j) {
                invalidate_barrier(k_ready + j);
                invalidate_barrier(k_free + j);
            }
            for (int j = 0; j < DStages; ++j) {
                invalidate_barrier(d_ready + j);
                invalidate_barrier(d_free + j);
            }
        }
    }
    if constexpr (Trace) {
        stamps[4] = timer();
        if (!lane) {
            if (warp == 3)
                stamps[2] = stamps[1];
            unsigned long long *dst =
                p.trace + ((size_t(req) * gridDim.x + blockIdx.x) * (4 + Groups * 4) + warp) * 5;
            for (int i = 0; i < 5; ++i)
                dst[i] = stamps[i];
        }
    }
}

} // namespace block_indexer
