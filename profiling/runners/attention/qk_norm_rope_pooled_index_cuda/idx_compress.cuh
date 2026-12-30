// idx_compress.cuh: the pooled index-key branch of the one-launch prologue (decode requests AND prefill pieces).
//
// Per request r (rows cu[r]..cu[r+1] of this launch, positions past[r] .. past[r] + n - 1):
//   * index-K row (bf16, 128 at column idx_col of the packed qkv): RMSNorm with Gemma weight (1 + gamma), NeoX RoPE on
//     the leading 64 dims (irope fp32 [npos, 64] = cos 32 | sin 32), bf16;
//   * every 16-token block completed by this launch: 4 window centroids (softmax(<k_j, u> / sqrt(128)) pooling of 4
//     consecutive rows, rounded once to bf16), NVFP4 coded (E2M1 midpoint codes, E4M3 scale = amax / 6 per 16 dims)
//     into ki[(page * bpp + blk % bpp) * 4 + win % 4, 64 B] and kis[..., 8 B], page = ptab[r, blk / bpp];
//   * ring contract: after the launch, ring[rid, pos % 32] holds row pos for every pos of the request's open block
//     [16 * floor((past + n) / 16), past + n) (rows a later launch pools); other slots are unspecified. Rows of the
//     open block from before this launch are read from the ring (the first windows of the piece).
// Work split (index blocks of 4 warps; warp w = row w of the window, lane l = dims [4l, 4l + 4); cross-row softmax and
// centroid through 2 KB of shared memory, one window per block pass):
//   * n <= 16 (decode / verify): 4 block lanes, lane b takes windows w0 + b, w0 + b + 4, ...; every new
//     row is written to the ring (no slot alias below 17 rows).
//   * n > 16 (prefill piece): lane 0 first pools the head windows that hold rows from before the launch (read from the
//     ring), then writes the open tail block's new rows to the ring (after the barrier: tail slots can alias head
//     slots); lanes 1.. pool the body windows (all rows new, read from qkv, no ring traffic), IDX_WINDOWS_PER_BLOCK
//     each, strided. No serial walk over the piece.
// Fusion API: blocks [0, nidx) call idx_compress_block(p, blockIdx.x, warp, lane) with exactly 4 warps; every thread
// must call it (__syncthreads). imap[b] = (request, block lane) and ioff[r] = first index block of request r come from
// the host (index_block_count / build_index_map in this runner package), from the per-request row counts and pasts.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace idxk {

constexpr int IDIM = 128, IROPE = 64;

struct IdxParams {
  const __nv_bfloat16* qkv; int64_t qkv_stride; int idx_col;
  const __nv_bfloat16* gamma;  // [128] (Gemma: weight = 1 + gamma)
  const __nv_bfloat16* u;      // [128] pooling query
  const float* irope;          // [npos, 64] fp32
  const int* cu; const int* past; const int* rid;
  const int* ptab; int64_t ptab_pitch; int bpp;
  __nv_bfloat16* ring;         // [nring, 32, 128]
  uint8_t* ki; uint8_t* kis;   // [nslots * 4, 64], [nslots * 4, 8]
  float eps; float sm_scale;
};

__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}


constexpr int IDX_BLOCKS_PER_DECODE_REQ = 4;  // n <= 16
constexpr int IDX_WINDOWS_PER_BLOCK = 4;      // body windows per index block of a prefill piece
constexpr int IDX_PARALLEL_MAX_ROWS = 16;     // above: head/tail on lane 0, body windows spread

struct WinCtx {
  const IdxParams* p; int req, row0, nrows, past; __nv_bfloat16* ring_base; float g[4], uu[4];
};

__device__ __forceinline__ void process_window(const WinCtx& c, int win, bool write_ring, int w, int lane,
                                               float* s_lg, float4 (*s_k)[32]) {
  const IdxParams& P = *c.p;
  const int req = c.req, row0 = c.row0, nrows = c.nrows, past = c.past;
  __nv_bfloat16* ring_base = c.ring_base;
  const float* g = c.g; const float* uu = c.uu;
  const int d0 = lane * 4;
  const bool rope_lane = lane < IROPE / 4, first = lane < IROPE / 8;
  const int j0 = (lane & 7) * 4;
    const int blk = win / 4;
    const bool done = past + nrows >= blk * 16 + 16;
    const int wpos = win * 4 + w;
    const bool isnew = wpos >= past && wpos < past + nrows;
    // one load round: the row (qkv or ring), its rope row, the page entry
    uint2 v = make_uint2(0u, 0u);
    if (isnew)
      v = *reinterpret_cast<const uint2*>(P.qkv + (int64_t)(row0 + wpos - past) * P.qkv_stride + P.idx_col + d0);
    else if (wpos < past && done)
      v = *reinterpret_cast<const uint2*>(ring_base + (int64_t)(wpos % 32) * IDIM + d0);
    float4 cs = make_float4(1.f, 1.f, 1.f, 1.f), sn = make_float4(0.f, 0.f, 0.f, 0.f);
    if (isnew && rope_lane) {
      cs = *reinterpret_cast<const float4*>(P.irope + (int64_t)wpos * IROPE + j0);
      sn = *reinterpret_cast<const float4*>(P.irope + (int64_t)wpos * IROPE + IROPE / 2 + j0);
    }
    int64_t page = 0;
    if (done && w == 0) page = P.ptab[(int64_t)req * P.ptab_pitch + blk / P.bpp];
    float x[4];
    {
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v);
      const float2 a = __bfloat1622float2(vb[0]), b = __bfloat1622float2(vb[1]);
      x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
    }
    float k[4] = {x[0], x[1], x[2], x[3]};
    if (isnew) {  // warp-uniform
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) ss = __fadd_rn(ss, __fmul_rn(x[e], x[e]));
      ss = wsum(ss);
      const float rs = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / IDIM), P.eps));
      float y[4], pr[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) y[e] = __fmul_rn(__fmul_rn(x[e], rs), g[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) pr[e] = __shfl_xor_sync(0xffffffffu, y[e], 8);
      if (rope_lane) {
        const float c[4] = {cs.x, cs.y, cs.z, cs.w}, s_[4] = {sn.x, sn.y, sn.z, sn.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float a = __fmul_rn(y[e], c[e]), b = __fmul_rn(pr[e], s_[e]);
          y[e] = first ? __fsub_rn(a, b) : __fadd_rn(a, b);
        }
      }
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(y[0], y[1]), o1 = __floats2bfloat162_rn(y[2], y[3]);
      uint2 ov;
      reinterpret_cast<__nv_bfloat162*>(&ov)[0] = o0;
      reinterpret_cast<__nv_bfloat162*>(&ov)[1] = o1;
      if (write_ring) *reinterpret_cast<uint2*>(ring_base + (int64_t)(wpos % 32) * IDIM + d0) = ov;
      const float2 f0 = __bfloat1622float2(o0), f1 = __bfloat1622float2(o1);
      k[0] = f0.x; k[1] = f0.y; k[2] = f1.x; k[3] = f1.y;
    }
    if (!done) return;  // block-uniform: no barrier skipped by part of the block
    float t = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) t = __fadd_rn(t, __fmul_rn(k[e], uu[e]));
    t = __fmul_rn(wsum(t), P.sm_scale);
    if (lane == 0) s_lg[w] = t;
    __syncthreads();
    const float l0 = s_lg[0], l1 = s_lg[1], l2 = s_lg[2], l3 = s_lg[3];
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = __expf(__fsub_rn(l0, mx)), e1 = __expf(__fsub_rn(l1, mx)), e2 = __expf(__fsub_rn(l2, mx)),
                e3 = __expf(__fsub_rn(l3, mx));
    const float es = __fadd_rn(__fadd_rn(e0, e1), __fadd_rn(e2, e3));
    const float ew = w == 0 ? e0 : w == 1 ? e1 : w == 2 ? e2 : e3;
    const float wg = div_full(ew, es);
    s_k[w][lane] = make_float4(__fmul_rn(k[0], wg), __fmul_rn(k[1], wg), __fmul_rn(k[2], wg), __fmul_rn(k[3], wg));
    __syncthreads();
    if (w == 0) {
      const float4 a0 = s_k[0][lane], a1 = s_k[1][lane], a2 = s_k[2][lane], a3 = s_k[3][lane];
      const float p0[4] = {a0.x, a0.y, a0.z, a0.w}, p1[4] = {a1.x, a1.y, a1.z, a1.w};
      const float p2[4] = {a2.x, a2.y, a2.z, a2.w}, p3[4] = {a3.x, a3.y, a3.z, a3.w};
      float cen[4], av[4], amax = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        cen[e] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(__fadd_rn(p0[e], p1[e]), __fadd_rn(p2[e], p3[e]))));
        av[e] = fabsf(cen[e]);
        amax = fmaxf(amax, av[e]);
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const __nv_fp8_storage_t sf8 = __nv_cvt_float_to_fp8(__fmul_rn(amax, 1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
      const float s3 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf8, __NV_E4M3)));
      int code[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float a = av[e];
        int c = (a > 0.25f * s3) + (a >= 0.75f * s3) + (a > 1.25f * s3) + (a >= 1.75f * s3) + (a > 2.5f * s3) +
                (a >= 3.5f * s3) + (a > 5.0f * s3);
        code[e] = (s3 > 0.f ? c : 0) | (cen[e] < 0.f ? 8 : 0);
      }
      const int64_t row = ((int64_t)page * P.bpp + blk % P.bpp) * 4 + win % 4;
      const uint16_t packed = (uint16_t)((code[0] | (code[1] << 4)) | ((code[2] | (code[3] << 4)) << 8));
      *reinterpret_cast<uint16_t*>(P.ki + row * (IDIM / 2) + lane * 2) = packed;
      if ((lane & 3) == 0) P.kis[row * (IDIM / 16) + lane / 4] = (uint8_t)sf8;
    }
    __syncthreads();  // s_lg / s_k reused by the next window
}

__device__ __forceinline__ void idx_compress_block(const IdxParams& p, const int2* imap, const int* ioff, int bid,
                                                   int w, int lane) {
  __shared__ float s_lg[4];
  __shared__ float4 s_k[4][32];
  const int2 m = imap[bid];
  WinCtx c;
  c.p = &p; c.req = m.x;
  const int bl = m.y;
  c.row0 = p.cu[c.req];
  c.nrows = p.cu[c.req + 1] - c.row0;
  c.past = p.past[c.req];
  c.ring_base = p.ring + (int64_t)p.rid[c.req] * 32 * IDIM;
  {
    const int d0 = lane * 4;
    const uint2 gv = *reinterpret_cast<const uint2*>(p.gamma + d0);
    const uint2 uv = *reinterpret_cast<const uint2*>(p.u + d0);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float2 a = __bfloat1622float2(gb[e]), b = __bfloat1622float2(ub[e]);
      c.g[2 * e] = __fadd_rn(1.0f, a.x); c.g[2 * e + 1] = __fadd_rn(1.0f, a.y);
      c.uu[2 * e] = b.x; c.uu[2 * e + 1] = b.y;
    }
  }
  const int past = c.past, end = c.past + c.nrows;
  const int iw0 = (past / 16) * 4, iw1 = (end + 3) / 4;
  if (c.nrows <= IDX_PARALLEL_MAX_ROWS) {
    for (int win = iw0 + bl; win < iw1; win += IDX_BLOCKS_PER_DECODE_REQ) process_window(c, win, true, w, lane, s_lg, s_k);
    return;
  }
  const int head_end = (past + 3) / 4;   // windows [iw0, head_end) hold rows from before the launch
  const int open_win = (end / 16) * 4;   // windows of the open (incomplete) tail block
  if (bl == 0) {
    for (int win = iw0; win < head_end; ++win) process_window(c, win, false, w, lane, s_lg, s_k);  // done, barriers
    __syncthreads();  // every head ring read is complete before a tail slot is written
    for (int win = open_win; win < iw1; ++win) process_window(c, win, true, w, lane, s_lg, s_k);  // not done: ring only
    return;
  }
  const int nbody = ioff[c.req + 1] - ioff[c.req] - 1;
  for (int win = head_end + bl - 1; win < open_win; win += nbody) process_window(c, win, false, w, lane, s_lg, s_k);
}

}  // namespace idxk
