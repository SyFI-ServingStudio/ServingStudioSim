#include "row.cuh"
// One statically sized thread-block cluster per request: request-local barriers
// protect the selected union, but no inter-request synchronization is needed.
#define run run_tiled_unused
#include "core.cu"
#undef run
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#ifndef CLUSTER_THREADS
#define CLUSTER_THREADS 256
#endif
#ifndef CLUSTER_CTAS
#define CLUSTER_CTAS 8
#endif
// Width one keeps a compact portable cluster regardless of the width-eight
// geometry.
template <int N> constexpr int group_ctas = N == 2048 ? 8 : CLUSTER_CTAS;
template <int N>
constexpr int group_threads = N == 2048 ? 256 : CLUSTER_THREADS;
#ifndef PREFETCH_ROWS
#define PREFETCH_ROWS 0
#endif
#ifndef FAST_SELECT
#define FAST_SELECT 0
#endif
#ifndef INLINE_PREF
#define INLINE_PREF 0
#endif
constexpr int PREF = PREFETCH_ROWS;
constexpr bool FS = FAST_SELECT;
#ifndef SPLIT_ARRIVE
#define SPLIT_ARRIVE 0
#endif
#ifndef DIRECT_OWNER
#define DIRECT_OWNER 0
#endif
#ifndef REMOTE_FOLLOW
#define REMOTE_FOLLOW 0
#endif
#ifndef PDL
#define PDL 0
#endif
constexpr bool DIRECT = DIRECT_OWNER;
__device__ __forceinline__ int choose_d(int k, int limit,
                                        const unsigned short *slots,
                                        const U *bits, const int *ends) {
  if constexpr (FS) {
    int lo = 0, hi = limit / 32 - 1;
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (ends[mid] > k)
        hi = mid;
      else
        lo = mid + 1;
    }
    return 32 * lo + __fns(~bits[lo], 0, k - (lo ? ends[lo - 1] : 0) + 1);
  } else
    return slots[k];
}
__device__ __forceinline__ unsigned psa(const void *p) {
  return __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void p_wait(unsigned b) {
  asm volatile("{.reg .pred P; HSW: mbarrier.try_wait.parity.shared::cta.b64 "
               "P,[%0],0; @!P bra.uni HSW;}" ::"r"(b)
               : "memory");
}
template <int N, bool IO, int CC = group_ctas<N>>
__global__ void __cluster_dims__(CC, 1, 1)
    cluster_leader(State a, const uint4 *host, uint4 *dev) {
  constexpr int T = group_threads<N>, CH = N / CC, UITEM = CH / T;
  static_assert(CH % T == 0);
  using Scan = cub::BlockScan<int, T>;
  __shared__ typename Scan::TempStorage scan;
  __shared__ unsigned pin[N / 32], combined[N / 32];
  __shared__ int win[CH], cnt, M, beg, last;
  extern __shared__ __align__(128) unsigned short slots[];
  constexpr int PF = IO ? PREF : 0;
  uint4 *stage = (uint4 *)(slots + (FS ? 0 : N));
  __shared__ int wordEnd[FS ? N / 32 : 1];
  __shared__ __align__(8) unsigned long long barrier;
  __shared__ int phr[PF ? PF : 1], pdst[PF ? PF : 1];
  const int rank = blockIdx.x, r = blockIdx.y, t = threadIdx.x, lane = t & 31,
            warp = t >> 5;
#if ASSIST_FOLLOW
  if(!r&&!rank&&t<3)a.hand[a.R+t]=0;
#endif
  auto cluster = cg::this_cluster();
  const int rb = r * a.B;
  __shared__ int offsets[CC];
  int *scratch = a.winners + r * N;
  int *p2s = a.p2s + r * a.C;
  int p[UITEM], s[UITEM];
  if (!t) {
    cnt = 0;
    if constexpr (PF)
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1; "
                   "fence.proxy.async.shared::cta;" ::"r"(psa(&barrier))
                   : "memory");
  }
  for (int j = t; j < N / 32; j += T)
    pin[j] = 0;
  __syncthreads();
  if constexpr (PDL)
    asm volatile("griddepcontrol.wait;" ::: "memory");
  const int h = a.hand[r], hl = a.hl[r], end = a.end[r];
#pragma unroll
  for (int j = 0; j < UITEM; j++)
    p[j] = a.top[r * N + rank * CH + t + j * T];
#pragma unroll
  for (int j = 0; j < UITEM; j++) {
    s[j] = -1;
    if (unsigned(p[j]) < unsigned(hl))
      asm("ld.relaxed.gpu.global.s32 %0,[%1];"
          : "=r"(s[j])
          : "l"(p2s + p[j])
          : "memory");
  }
#pragma unroll
  for (int jj = 0; jj < UITEM; jj++) {
    int j = INLINE_PREF == 2 ? UITEM - 1 - jj : jj;
    bool hostPos = unsigned(p[j]) < unsigned(hl);
    int idx = rank * CH + t + j * T;
    bool won = false;
    if (hostPos && s[j] == -1) {
      int tag = DIRECT ? (-2 - idx) : -2, old = atomicCAS(p2s + p[j], -1, tag);
      won = old == -1;
      if constexpr (DIRECT)
        s[j] = won ? tag : old;
    }
    int k = append(won, &cnt);
    if (won) {
      win[k] = p[j];
      if constexpr (DIRECT)
        a.refs[r * N + idx] = k;
      if constexpr (PF && INLINE_PREF) {
        if (k < PF) {
          int pos = p[j],
              hr = a.bt[r * ((a.C + 63) / 64) + pos / 64] * 64 + (pos & 63);
          phr[k] = hr;
          asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0]," HS_ROW_IMM ";" ::"r"(
                           psa(&barrier))
                       : "memory");
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx:"
                       ":bytes [%0],[%1]," HS_ROW_IMM ",[%2];" ::"r"(psa(stage + k * kRowVec)),
                       "l"(host + (long long)hr * kRowVec), "r"(psa(&barrier))
                       : "memory");
        }
      }
    }
    if (!(PF && INLINE_PREF) && s[j] >= 0) {
      int d = rel(s[j], h, a.B);
      if (d < N)
        atomicOr(pin + d / 32, 1u << (d & 31));
    }
  }
  if constexpr (PF && INLINE_PREF) {
#pragma unroll
    for (int j = 0; j < UITEM; j++)
      if (s[j] >= 0) {
        int d = rel(s[j], h, a.B);
        if (d < N)
          atomicOr(pin + d / 32, 1u << (d & 31));
      }
  }
  __syncthreads();
  if constexpr (DIRECT) {
    for (int j = t; j < N / 32; j += T)
      scratch[rank * (N / 32) + j] = pin[j];
    if (!t)
      scratch[CC * (N / 32) + rank] = cnt;
  } else if (!t)
    a.refs[r * N + rank] = cnt;
  if constexpr (SPLIT_ARRIVE)
    cluster.barrier_arrive();
  // Capture host data as soon as a CTA knows its unique misses. The device
  // victim is not needed until the store, so allocation overlaps the PCIe
  // reads.
  int take = 0;
  if constexpr (PF) {
    take = min(PF, cnt);
    if constexpr (INLINE_PREF) {
      if (!t && take)
        asm volatile(
            "mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(psa(&barrier))
            : "memory");
    } else {
      if (t < take) {
        int pos = win[t];
        int hr = a.bt[r * ((a.C + 63) / 64) + pos / 64] * 64 + (pos & 63);
        phr[t] = hr;
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::"
                     "bytes [%0],[%1]," HS_ROW_IMM ",[%2];" ::"r"(psa(stage + t * kRowVec)),
                     "l"(host + (long long)hr * kRowVec), "r"(psa(&barrier))
                     : "memory");
      }
      if (!t && take)
        asm volatile(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(
                psa(&barrier)),
            "r"(take * kRowBytes)
            : "memory");
    }
  }
  if constexpr (SPLIT_ARRIVE)
    cluster.barrier_wait();
  else
    cluster.sync(); // p2s claims, counts, and DSM pin bits now visible
  if (warp == 0) {
    int z = lane < CC ? (DIRECT ? scratch[CC * (N / 32) + lane]
                                : a.refs[r * N + lane])
                      : 0,
        x = z;
#pragma unroll
    for (int d = 1; d < CC; d <<= 1) {
      int y = __shfl_up_sync(~0u, x, d);
      if (lane >= d)
        x += y;
    }
    if (DIRECT && lane < CC)
      offsets[lane] = x - z;
    if (lane == rank)
      beg = x - z;
    if (lane == CC - 1) {
      M = x;
      if (!rank)
        a.cnt[r] = x;
    }
  }
  int limit = FAST;
  __syncthreads();
  if (M) {
    // Load peers' pin masks before any producer exits. Only read a wider band
    // on overflow.
    if (t < FAST / 32) {
      unsigned bits = 0;
#pragma unroll
      for (int c = 0; c < CC; c++)
        bits |= DIRECT ? (U)scratch[c * (N / 32) + t]
                       : *cluster.map_shared_rank(pin + t, c);
      combined[t] = bits;
    }
    __syncthreads();
    if (!warp) {
      int z = lane < FAST / 32 ? __popc(~combined[lane]) : 0;
      if constexpr (FS) {
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
          int y = __shfl_up_sync(~0u, z, delta);
          if (lane >= delta)
            z += y;
        }
        if (lane < FAST / 32)
          wordEnd[lane] = z;
        if (lane == 31)
          last = z;
      } else {
        z = __reduce_add_sync(~0u, z);
        if (!lane)
          last = z;
      }
    }
    __syncthreads();
    limit = M > last ? N : FAST;
    if (limit == N) {
      for (int j = t + FAST / 32; j < N / 32; j += T) {
        unsigned bits = 0;
#pragma unroll
        for (int c = 0; c < CC; c++)
          bits |= DIRECT ? (U)scratch[c * (N / 32) + j]
                         : *cluster.map_shared_rank(pin + j, c);
        combined[j] = bits;
      }
      __syncthreads();
    }
    if constexpr (FS) {
      if (limit == N) {
        int prev = 0;
        for (int base = 0; base < N / 32; base += T) {
          int j = base + t;
          int z = j < N / 32 ? __popc(~combined[j]) : 0, off, sum;
          Scan(scan).ExclusiveSum(z, off, sum);
          if (j < N / 32)
            wordEnd[j] = prev + off + z;
          prev += sum;
          __syncthreads();
        }
      }
    } else
      for (int base = 0, count = 0; count < M && base < limit; base += T) {
        int d = base + t, ok = d < limit && !(combined[d / 32] & (1u << lane));
        int idx, num;
        Scan(scan).ExclusiveSum(ok, idx, num);
        idx += count;
        if (ok && idx < M) {
          slots[idx] = d;
          if (idx == M - 1)
            last = d + 1;
        }
        count += num;
        __syncthreads();
      }
    if (!FS && !rank && !t)
      a.hand[r] = phys(last, h, a.B);
    for (int j = t; j < cnt; j += T) {
      int k = beg + j, dist = choose_d(k, limit, slots, combined, wordEnd);
      if (FS && k == M - 1)
        a.hand[r] = phys(dist + 1, h, a.B);
      int slot = phys(dist, h, a.B), p = win[j], dest = rb + slot;
      int old = a.s2p[dest];
      if (old >= 0)
        p2s[old] = -1;
      a.s2p[dest] = p;
      p2s[p] = slot;
      int hr = (PF && j < take)
                   ? phr[j]
                   : (a.bt[r * ((a.C + 63) / 64) + p / 64] * 64 + (p & 63));
      a.src[r * N + k] = hr;
      a.dst[r * N + k] = dest;
      if (PF && j < take)
        pdst[j] = dest;
    }
    // The side worker may use a different physical memory fence domain. Publish
    // the compact plan to system scope before its CUDA-visible dependency.
    if constexpr (REMOTE_FOLLOW)
      __threadfence_system();
    if constexpr (DIRECT)
      __syncthreads();
    else
      cluster.sync(); // orders all new mappings and protects remotely read DSM
                      // lifetime
  }
  if constexpr (REMOTE_FOLLOW) {
    if (!M && rank == 0 && lane == CC - 1 && warp == 0)
      __threadfence_system();
  }
#pragma unroll
  for (int j = 0; j < UITEM; j++) {
    int pos = p[j], v = -1;
    if (unsigned(pos) < unsigned(hl)) {
      int sl = s[j];
      if (sl < 0) {
        if constexpr (DIRECT) {
          int oid = -2 - sl, k = offsets[oid / CH] + a.refs[r * N + oid];
          sl = phys(choose_d(k, limit, slots, combined, wordEnd), h, a.B);
        } else
          sl = p2s[pos];
      }
      v = rb + sl;
    } else if (pos >= hl && pos < end)
      v = a.tail_cap < 0 ? -3 - (pos - hl)
                         : a.R * a.B + r * a.tail_cap + pos - hl;
    a.out[r * N + rank * CH + t + j * T] = v;
  }
  if constexpr (PDL >= 2) {
    if (!t)
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  if constexpr (PF) {
    if (take) {
      p_wait(psa(&barrier));
      for (int v = t; v < take * kRowVec; v += T) {
        int j = v / kRowVec;
        dev[(long long)pdst[j] * kRowVec + v - j * kRowVec] = stage[v];
      }
    }
    for (int j = take + warp; j < cnt; j += T / 32) {
      int k = r * N + beg + j;
      const uint4 *src = host + (long long)a.src[k] * kRowVec + lane;
      uint4 *dst = dev + (long long)a.dst[k] * kRowVec + lane;
      uint4 lo = hostload(src), hi;
      if (lane < kRowTail)
        hi = hostload(src + 32);
      dst[0] = lo;
      if (lane < kRowTail)
        dst[32] = hi;
    }
  } else if (IO) {
    constexpr int ILP = 2;
    for (int base = (rank * (T / 32) + warp) * ILP; base < M;
         base += CC * (T / 32) * ILP) {
      uint4 lo[ILP], hi[ILP];
      uint4 *d[ILP];
#pragma unroll
      for (int j = 0; j < ILP; j++)
        if (base + j < M) {
          int k = r * N + base + j;
          auto *s = host + (long long)a.src[k] * kRowVec + lane;
          d[j] = dev + (long long)a.dst[k] * kRowVec + lane;
          lo[j] = hostload(s);
          if (lane < kRowTail)
            hi[j] = hostload(s + 32);
        }
#pragma unroll
      for (int j = 0; j < ILP; j++)
        if (base + j < M) {
          d[j][0] = lo[j];
          if (lane < kRowTail)
            d[j][32] = hi[j];
        }
    }
  }
}
extern "C" int prepare_cluster() {
  if constexpr (PREF) {
    static int configured = 0;
    if (!configured) {
      auto rc =
          cudaFuncSetAttribute(cluster_leader<16384, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (FS ? 0 : 16384 * 2) + kRowBytes * PREF);
      if (rc)
        return rc;
      rc = cudaFuncSetAttribute(cluster_leader<2048, true>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (FS ? 0 : 2048 * 2) + kRowBytes * PREF);
      if (rc)
        return rc;
      configured = 1;
    }
  }
  return cudaSuccess;
}
extern "C" int run(State *p, void *h, void *d, int op, int g, int ilp,
                   cudaStream_t stream) {
  State a = *p;
  int n = a.w * a.K;
  if (n != 16384 && n != 2048)
    return run_tiled_unused(&a, h, d, op, g, ilp, stream);

#if PDL
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(n == 2048 ? 8 : CLUSTER_CTAS, a.R);
  cfg.blockDim = dim3(n == 2048 ? 256 : CLUSTER_THREADS);
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
#define LAUNCH(N, IO)                                                          \
  do {                                                                         \
    cfg.dynamicSmemBytes = (FS ? 0 : N * 2) + (IO ? PREF * kRowBytes : 0);           \
    auto rc = cudaLaunchKernelEx(&cfg, cluster_leader<N, IO>, a,               \
                                 (const uint4 *)h, (uint4 *)d);                \
    if (rc)                                                                    \
      return rc;                                                               \
  } while (0)
#else
#define LAUNCH(N, IO)                                                          \
  cluster_leader<N, IO><<<dim3(group_ctas<N>, a.R), group_threads<N>,          \
                          (FS ? 0 : N * 2) + (IO ? PREF * kRowBytes : 0), stream>>>( \
      a, (const uint4 *)h, (uint4 *)d)
#endif
  if (op == 0) {
    if (n == 16384) {
      LAUNCH(16384, false);
    } else {
      LAUNCH(2048, false);
    }
  }
  if (op == 3) {
    if (n == 16384) {
      LAUNCH(16384, true);
    } else {
      LAUNCH(2048, true);
    }
  }
  if (op == 2 || op == 4)
    return run_tiled_unused(&a, h, d, 4, g, ilp, stream);
  return cudaGetLastError();
}
