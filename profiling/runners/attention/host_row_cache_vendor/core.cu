#include "row.cuh"
// Three ordered stages. Only stage A looks at the complete top-k in the common
// case.
#include <climits>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
using I = int32_t;
using U = uint32_t;
constexpr int T = 256, TILE = 512, FAST = 512, MAX = 16384;
struct State {
  I R, B, C, w, K, tail_cap;
  I *top, *hl, *end, *bt, *p2s, *s2p, *hand, *out, *small, *winners, *refs, *wc,
      *rc, *src, *dst, *cnt;
};
__device__ __forceinline__ int rel(int x, int h, int B) {
  int d = x - h;
  return d < 0 ? d + B : d;
}
__device__ __forceinline__ int phys(int d, int h, int B) {
  int x = d + h;
  return x >= B ? x - B : x;
}
// Warp-coalesced reservations into a block's own slice; no global
// appender/reset.
__device__ __forceinline__ int append(bool flag, int *cnt) {
  U bits = __ballot_sync(~0u, flag);
  int base = 0;
  if (bits) {
    if (!(threadIdx.x & 31))
      base = atomicAdd(cnt, __popc(bits));
    base = __shfl_sync(~0u, base, 0);
  }
  return base + __popc(bits & ((1u << (threadIdx.x & 31)) - 1));
}
__global__ void lookup(State a) {
  int r = blockIdx.y, b = blockIdx.x, t = threadIdx.x, n = a.w * a.K,
      nt = gridDim.x;
  int base = r * n + b * TILE, h = a.hand[r], hl = a.hl[r], end = a.end[r],
      dev0 = r * a.B;
  I *map = a.p2s + (long long)r * a.C;
  __shared__ int win, all;
  if (t == 0) {
    win = 0;
    all = 0;
  }
  __syncthreads();
// Use an atomic relaxed load: neighboring blocks can claim nonresidents
// concurrently.
#pragma unroll
  for (int off = 0; off < TILE; off += T) {
    int i = b * TILE + t + off;
    bool valid = i < n;
    int p = valid ? a.top[base + t + off] : -1;
    bool host = unsigned(p) < unsigned(hl);
    int s = -1;
    if (host)
      asm("ld.relaxed.gpu.global.s32 %0,[%1];"
          : "=r"(s)
          : "l"(map + p)
          : "memory");
    bool missing = host && s < 0;
    bool won = missing && s == -1 && atomicCAS(map + p, -1, -2) == -1;
    int ii = append(won, &win);
    if (won)
      a.winners[base + ii] = p;
    int jj = append(missing, &all);
    if (missing)
      a.refs[base + jj] = i;
    int v = -1;
    if (host && s >= 0) {
      v = dev0 + s;
      int d = rel(s, h, a.B);
      if (d < FAST)
        atomicOr((U *)a.small + r * (FAST / 32) + d / 32, 1u << (d & 31));
    } else if (p >= hl && p < end)
      v = a.tail_cap < 0 ? -3 - (p - hl) : a.R * a.B + r * a.tail_cap + p - hl;
    if (valid)
      a.out[base + t + off] = v;
  }
  __syncthreads();
  if (t == 0) {
    a.wc[r * nt + b] = win;
    a.rc[r * nt + b] = all;
  }
}
__global__ void allocate(State a) {
  using Scan = cub::BlockScan<int, T>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ U pin[MAX / 32];
  __shared__ int offsets[MAX / TILE + 1], last;
  extern __shared__ unsigned short slots[]; // only touched if chosen
  int r = blockIdx.x, t = threadIdx.x, n = a.w * a.K,
      nt = (n + TILE - 1) / TILE, h = a.hand[r];
  int num = t < nt ? a.wc[r * nt + t] : 0, begin, M;
  Scan(tmp).ExclusiveSum(num, begin, M);
  if (t < nt)
    offsets[t] = begin;
  int f = min(FAST, min(n, a.B));
  if (t < FAST / 32) {
    pin[t] = (U)a.small[r * (FAST / 32) + t];
    a.small[r * (FAST / 32) + t] = 0;
  }
#if ASSIST_FOLLOW
  if(!r&&t<3)a.hand[a.R+t]=0;
#endif
  if (!t)
    a.cnt[r] = M;
  __syncthreads();
  if (!M)
    return;
  int free512 = 0;
  if (t < 32) {
    free512 = t < (f + 31) / 32 ? __popc(~pin[t]) : 0;
    for (int d = 16; d; d /= 2)
      free512 += __shfl_down_sync(~0u, free512, d);
    if (!t)
      last = free512;
  }
  __syncthreads();
  bool full = M > last;
  // If the short window is exhausted, reconstruct protection from the already
  // resolved hits. The full n-slot window always has space: at most n-M
  // resident hits are selected.
  if (full) {
    for (int j = t + FAST / 32; j < (n + 31) / 32; j += T)
      pin[j] = 0;
    __syncthreads();
    for (int i = t; i < n; i += T) {
      int s = a.out[r * n + i] - r * a.B;
      if (unsigned(s) < unsigned(a.B)) {
        int d = rel(s, h, a.B);
        if (d >= FAST && d < n)
          atomicOr(pin + d / 32, 1u << (d & 31));
      }
    }
    __syncthreads();
  }
  int count = 0;
  int limit = full ? n : f;
  for (int base = 0; count < M && base < limit; base += T) {
    int d = base + t, ok = d < limit && !(pin[d / 32] & (1u << (d & 31)));
    int j, s;
    Scan(tmp).ExclusiveSum(ok, j, s);
    int k = count + j;
    if (ok && k < M) {
      slots[k] = d;
      if (k == M - 1)
        last = d + 1;
    }
    count += s;
    __syncthreads();
  }
  if (!t)
    a.hand[r] = phys(last, h, a.B);
  int lane = t & 31;
  for (int b = t / 32; b < nt; b += T / 32) {
    int len = a.wc[r * nt + b], start = offsets[b];
    for (int j = lane; j < len; j += 32) {
      int k = start + j, s = phys(slots[k], h, a.B),
          p = a.winners[r * n + b * TILE + j];
      int old = a.s2p[r * a.B + s];
      if (old >= 0)
        a.p2s[r * a.C + old] = -1;
      a.s2p[r * a.B + s] = p;
      a.p2s[r * a.C + p] = s;
      a.src[r * n + k] = a.bt[r * ((a.C + 63) / 64) + p / 64] * 64 + (p & 63);
      a.dst[r * n + k] = r * a.B + s;
    }
  }
}
__device__ __forceinline__ uint4 hostload(const uint4 *p) { return __ldcg(p); }
template <bool PATCH, int ILP>
__global__ void gather(State a, const uint4 *__restrict__ host,
                       uint4 *__restrict__ dev) {
  int r = blockIdx.y, t = threadIdx.x, n = a.w * a.K,
      nt = (n + TILE - 1) / TILE, c = a.cnt[r];
  if (!c)
    return;
  if (PATCH) {
    for (int b = blockIdx.x * (T / 32) + t / 32; b < nt;
         b += gridDim.x * (T / 32)) {
      int len = a.rc[r * nt + b];
      for (int k = t & 31; k < len; k += 32) {
        int i = a.refs[r * n + b * TILE + k];
        int p = a.top[r * n + i];
        a.out[r * n + i] = r * a.B + a.p2s[r * a.C + p];
      }
    }
  }
  int lane = t & 31;
  for (int base = (blockIdx.x * (T / 32) + (t >> 5)) * ILP; base < c;
       base += gridDim.x * (T / 32) * ILP) {
    uint4 lo[ILP], hi[ILP];
    uint4 *dst[ILP];
#pragma unroll
    for (int j = 0; j < ILP; j++)
      if (base + j < c) {
        int k = r * n + base + j;
        const auto *s = host + (long long)a.src[k] * kRowVec + lane;
        dst[j] = dev + (long long)a.dst[k] * kRowVec + lane;
        lo[j] = hostload(s);
        if (lane < kRowTail)
          hi[j] = hostload(s + 32);
      }
#pragma unroll
    for (int j = 0; j < ILP; j++)
      if (base + j < c) {
        dst[j][0] = lo[j];
        if (lane < kRowTail)
          dst[j][32] = hi[j];
      }
  }
}
extern "C" int run(State *p, void *hp, void *dp, int op, int stripes, int ilp,
                   cudaStream_t stream) {
  State a = *p;
  int n = a.w * a.K;
  if (n > MAX || n > a.B || a.K % TILE != 0 || stripes <= 0)
    return (int)cudaErrorInvalidValue;
  if (op == 0 || op == 3)
    lookup<<<dim3(n / TILE, a.R), T, 0, stream>>>(a);
  if (op == 1 || op == 3)
    allocate<<<a.R, T, n * 2, stream>>>(a);
#define CP(P, J)                                                               \
  gather<P, J>                                                                 \
      <<<dim3(stripes, a.R), T, 0, stream>>>(a, (uint4 *)hp, (uint4 *)dp)
  if (op == 2 || op == 3) {
    if (ilp == 1) {
      CP(true, 1);
    } else if (ilp == 2) {
      CP(true, 2);
    } else {
      CP(true, 4);
    }
  }
  if (op == 4) {
    if (ilp == 1) {
      CP(false, 1);
    } else if (ilp == 2) {
      CP(false, 2);
    } else {
      CP(false, 4);
    }
  }
  return (int)cudaGetLastError();
}

// Bound the total number of occupied SMs independently of request count. A CTA
// issues many outstanding rows, then moves to its next request. A single launch
// may replay the plan for all three IndexShare layers, reducing stream events.
struct Followers {
  const uint4 *h[3];
  uint4 *d[3];
  int L;
};
template <int ILP> __global__ void stream_copy(State a, Followers f) {
  int lid = threadIdx.x & 31, warp = threadIdx.x / 32, nw = blockDim.x / 32,
      n = a.w * a.K;
  for (int r = blockIdx.x; r < a.R; r += gridDim.x) {
    int M = a.cnt[r];
    for (int b = warp * ILP; b < M; b += nw * ILP) {
      int hs[ILP], ds[ILP];
#pragma unroll
      for (int j = 0; j < ILP; j++)
        if (b + j < M) {
          hs[j] = a.src[r * n + b + j];
          ds[j] = a.dst[r * n + b + j];
        }
      for (int l = 0; l < f.L; l++) {
        uint4 lo[ILP], hi[ILP];
#pragma unroll
        for (int j = 0; j < ILP; j++)
          if (b + j < M) {
            const auto *s = f.h[l] + (long long)hs[j] * kRowVec + lid;
            lo[j] = hostload(s);
            if (lid < kRowTail)
              hi[j] = hostload(s + 32);
          }
#pragma unroll
        for (int j = 0; j < ILP; j++)
          if (b + j < M) {
            auto *d = f.d[l] + (long long)ds[j] * kRowVec + lid;
            d[0] = lo[j];
            if (lid < kRowTail)
              d[32] = hi[j];
          }
      }
    }
  }
}
extern "C" int follow(State *p, void *const *hp, void *const *dp, int L,
                      int blocks, int threads, int ilp, cudaStream_t stream) {
  if (L < 1 || L > 3 || blocks < 1 || threads % 32 || threads > 1024 ||
      threads < 32)
    return cudaErrorInvalidValue;
  Followers f{};
  f.L = L;
  for (int i = 0; i < L; i++) {
    f.h[i] = static_cast<const uint4 *>(hp[i]);
    f.d[i] = static_cast<uint4 *>(dp[i]);
  }
  if (ilp == 1)
    stream_copy<1><<<blocks, threads, 0, stream>>>(*p, f);
  else if (ilp == 2)
    stream_copy<2><<<blocks, threads, 0, stream>>>(*p, f);
  else
    stream_copy<4><<<blocks, threads, 0, stream>>>(*p, f);
  return cudaGetLastError();
}

extern "C" int hs_row_bytes(){return kRowBytes;}
