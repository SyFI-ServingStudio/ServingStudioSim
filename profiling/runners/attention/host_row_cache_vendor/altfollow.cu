#include "row.cuh"
// Alternative small-grid gather workers: flatten over requests and layers;
// either load several rows/warp before writing or issue a whole CTA tile via
// bulk TMA.
#include <cuda_runtime.h>
#ifndef REMOTE_FOLLOW
#define REMOTE_FOLLOW 0
#endif
#ifndef FOLLOWER_CLUSTER
#define FOLLOWER_CLUSTER 1
#endif
#ifndef SPECIALIZE_SINGLE
#define SPECIALIZE_SINGLE 0
#endif
struct Params {
  const int *src, *dst, *cnt;
  int R, n, L, target;
  const uint4 *h[3];
  uint4 *d[3];
};
__device__ __forceinline__ uint4 ro(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ void wr(uint4 *p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0],{%1,%2,%3,%4};" ::"l"(p), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ int4 prefix(Params a) {
  int lane = threadIdx.x & 31;
  int c = lane < a.R ? a.cnt[lane] : 0, x = c;
#pragma unroll
  for (int j = 1; j < 32; j <<= 1) {
    int v = __shfl_up_sync(~0u, x, j);
    if (lane >= j)
      x += v;
  }
  return make_int4(x - c, x, __shfl_sync(~0u, x, 31), 0);
}
template <int ILP, bool ONE = false> __global__ void flat(Params a) {
  int lane = threadIdx.x & 31,
      warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32,
      nw = gridDim.x * blockDim.x / 32;
  int4 p = prefix(a);
  int total = ONE ? p.z : p.z * a.L;
  if (a.target) {
    int active = min((int)gridDim.x, max(1, (total + a.target - 1) / a.target));
    if (blockIdx.x >= active)
      return;
    nw = active * blockDim.x / 32;
  }
  for (int base = warp * ILP; base < total; base += nw * ILP) {
    uint4 lo[ILP], hi[ILP];
    uint4 *dest[ILP];
#pragma unroll
    for (int j = 0; j < ILP; j++)
      if (base + j < total) {
        int flat = base + j,
            layer = ONE ? 0 : ((flat >= p.z) + (flat >= 2 * p.z)),
            k = flat - layer * p.z;
        unsigned vote = __ballot_sync(~0u, p.x <= k && k < p.y);
        int r = __ffs(vote) - 1, inner = k - __shfl_sync(~0u, p.x, r),
            idx = r * a.n + inner;
        const uint4 *src =
            (ONE ? a.h[0] : a.h[layer]) + (long long)a.src[idx] * kRowVec + lane;
        dest[j] =
            (ONE ? a.d[0] : a.d[layer]) + (long long)a.dst[idx] * kRowVec + lane;
        lo[j] = ro(src);
        if (lane < kRowTail)
          hi[j] = ro(src + 32);
      }
#pragma unroll
    for (int j = 0; j < ILP; j++)
      if (base + j < total) {
        wr(dest[j], lo[j]);
        if (lane < kRowTail)
          wr(dest[j] + 32, hi[j]);
      }
  }
  if constexpr (REMOTE_FOLLOW) {
    if (total)
      __threadfence_system();
  }
}
__device__ __forceinline__ unsigned smaddr(const void *p) {
  return __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbwait(unsigned b, unsigned phase) {
  asm volatile("{.reg .pred P; TMALT: mbarrier.try_wait.parity.shared::cta.b64 "
               "P,[%0],%1; @!P bra.uni TMALT;}" ::"r"(b),
               "r"(phase)
               : "memory");
}
template <int BATCH, bool ONE = false> __global__ void tflat(Params a) {
  int t = threadIdx.x;
  __shared__ int pref[33], M;
  __shared__ uint4 *target[BATCH];
  extern __shared__ __align__(128) uint4 buf[];
  __shared__ __align__(8) unsigned long long mb;
  unsigned ba = smaddr(&mb), phase = 0;
  if (t < 32) {
    int4 v = prefix(a);
    if (t < a.R)
      pref[t] = v.x;
    if (t == 31) {
      M = v.z;
      pref[a.R] = v.z;
    }
  }
  if (!t)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1; "
                 "fence.proxy.async.shared::cta;" ::"r"(ba)
                 : "memory");
  __syncthreads();
  int active = a.target ? min((int)gridDim.x,
                              max(1, (M * a.L + a.target - 1) / a.target))
                        : (int)gridDim.x;
  if (blockIdx.x >= active)
    return;
  for (int base = blockIdx.x * BATCH; base < M * a.L; base += active * BATCH) {
    int z = min(BATCH, M * a.L - base);
    for (int j = t; j < z; j += blockDim.x) {
      int f = base + j, l = ONE ? 0 : ((f >= M) + (f >= 2 * M)), k = f - l * M,
          lo = 0, hi = a.R;
      while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (pref[mid] <= k)
          lo = mid;
        else
          hi = mid;
      }
      int idx = lo * a.n + k - pref[lo];
      int hr = a.src[idx], dr = a.dst[idx];
      const uint4 *s = (ONE ? a.h[0] : a.h[l]) + (long long)hr * kRowVec;
      target[j] = (ONE ? a.d[0] : a.d[l]) + (long long)dr * kRowVec;
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::"
                   "bytes [%0],[%1]," HS_ROW_IMM ",[%2];" ::"r"(smaddr(buf + j * kRowVec)),
                   "l"(s), "r"(ba)
                   : "memory");
    }
    if (!t)
      asm volatile(
          "mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(ba),
          "r"(z * kRowBytes)
          : "memory");
    mbwait(ba, phase);
    phase ^= 1;
    __syncthreads();
    for (int i = t; i < z * kRowVec; i += blockDim.x) {
      int j = i / kRowVec;
      wr(target[j] + i - j * kRowVec, buf[i]);
    }
    __syncthreads();
  }
  if constexpr (REMOTE_FOLLOW) {
    if (M)
      __threadfence_system();
  }
}
#include "wide.cuh"

extern "C" int af_init() {
  cudaError_t e;
#define SET(B, S)                                                              \
  do {                                                                         \
    e = cudaFuncSetAttribute(                                                  \
        tflat<B, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, B * kRowBytes);    \
    if (e)                                                                     \
      return e;                                                                \
  } while (0)
  SET(128, false);
  SET(256, false);
  if constexpr (SPECIALIZE_SINGLE) {
    SET(128, true);
    SET(256, true);
  }
  return 0;
}
extern "C" int af_ex(const int *s, const int *d, const int *c, int R, int n,
                     void *const *h, void *const *v, int L, int blocks,
                     int threads, int mode, int target, cudaStream_t stream) {
  Params p{s, d, c, R, n, L, target};
  if (L < 1 || L > 3 || R > 32)
    return cudaErrorInvalidValue;
  for (int i = 0; i < L; i++) {
    p.h[i] = (uint4 *)h[i];
    p.d[i] = (uint4 *)v[i];
  }
#if REMOTE_FOLLOW || FOLLOWER_CLUSTER > 1
  cudaLaunchAttribute attrs[2]{};
  int na = 0;
  if constexpr (REMOTE_FOLLOW) {
    attrs[na].id = cudaLaunchAttributeMemSyncDomain;
    attrs[na++].val.memSyncDomain = cudaLaunchMemSyncDomainRemote;
  }
  if constexpr (FOLLOWER_CLUSTER > 1) {
    if (blocks % FOLLOWER_CLUSTER)
      return cudaErrorInvalidConfiguration;
    attrs[na].id = cudaLaunchAttributeClusterDimension;
    attrs[na].val.clusterDim.x = FOLLOWER_CLUSTER;
    attrs[na].val.clusterDim.y = attrs[na].val.clusterDim.z = 1;
    na++;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = na;
#define WORK(K, X, S, Z)                                                       \
  do {                                                                         \
    cfg.dynamicSmemBytes = Z;                                                  \
    auto rc = cudaLaunchKernelEx(&cfg, K<X, S>, p);                            \
    if (rc)                                                                    \
      return rc;                                                               \
  } while (0)
#else
#define WORK(K, X, S, Z) K<X, S><<<blocks, threads, Z, stream>>>(p)
#endif
#define F(X)                                                                   \
  do {                                                                         \
    if (SPECIALIZE_SINGLE && L == 1) {                                         \
      WORK(flat, X, true, 0);                                                  \
    } else {                                                                   \
      WORK(flat, X, false, 0);                                                 \
    }                                                                          \
  } while (0)
#define TM(X)                                                                  \
  do {                                                                         \
    if (SPECIALIZE_SINGLE && L == 1) {                                         \
      WORK(tflat, X, true, X * kRowBytes);                                           \
    } else {                                                                   \
      WORK(tflat, X, false, X * kRowBytes);                                          \
    }                                                                          \
  } while (0)
  switch (mode) {
  case -4:
#if HS_ROW_BYTES == 576
    if(L==1){WORK(wide_warp,4,true,0);}else{WORK(wide_warp,4,false,0);}
#else
    F(4);
#endif
    break;
  case -16:
#if HS_ROW_BYTES == 576
    if(threads==1024){if(L==1){WORK(wide_tile,1024,true,0);}else{WORK(wide_tile,1024,false,0);}}
    else if(threads==512){if(L==1){WORK(wide_tile,512,true,0);}else{WORK(wide_tile,512,false,0);}}
    else{return cudaErrorInvalidValue;}
#else
    F(4);
#endif
    break;
  case 1:
    F(1);
    break;
  case 2:
    F(2);
    break;
  case 4:
    F(4);
    break;
  case 8:
    F(8);
    break;
  case 32:
    TM(32);
    break;
  case 64:
    TM(64);
    break;
  case 128:
    TM(128);
    break;
  case 256:
    TM(256);
    break;
  default:
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
extern "C" int af(const int *s, const int *d, const int *c, int R, int n,
                  void *const *h, void *const *v, int L, int b, int t, int m,
                  cudaStream_t st) {
  return af_ex(s, d, c, R, n, h, v, L, b, t, m, 0, st);
}
