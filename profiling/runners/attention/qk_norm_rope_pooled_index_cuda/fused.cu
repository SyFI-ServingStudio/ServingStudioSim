// One launch for the attention prologue of a shared-K/V MQA layer with a pooled-key block indexer
// (kind qk_norm_rope_fp8_kv_write_pooled_index, backend cuda_one_launch). Grid: index blocks first
// (idx_compress.cuh: decode requests and prefill pieces), then main blocks.
// Main blocks: per (row, head) RMSNorm, NeoX RoPE on the leading 64 of 256 dims, fp8 query / shared-vector cache
// write, bit-identical to the triton_shared_kv backend of qk_norm_rope_fp8_kv_write. A head row is 16 lanes (lane l:
// RoPE pair dims {2l, 2l+1} and {32+2l, 33+2l}, plain dims [64+12l, 76+12l)), two rows per half-warp, 16 rows per
// block of 4 warps. Tail rows past the last row re-read the last row and skip their stores, so every lane reaches
// the full-mask row-sum shuffles.
// Source: m4codex attn_prologue_fuse lane, versions/f10_c9main_genidx (fused.cu + idx_compress.cuh, header only
// changed here).
#include "idx_compress.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace c6 {
constexpr int D = 256, U = 2, WARPS = 4, ROWS_PER_BLOCK = WARPS * 2 * U;

__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float div_full(float a, float b) {
    float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float rcp_approx(float b) {
    float r; asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b)); return r;
}
__device__ __forceinline__ uint32_t fp8x2(float a, float b) {
    return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t bf2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}

// 16 values per lane: v[0..1] rope-lo pair dims, v[2..3] rope-hi pair dims, v[4..15] the 12 plain dims
__device__ __forceinline__ void qk_body(int blk,
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw,
    const int64_t* __restrict__ pos, const __nv_bfloat16* __restrict__ cs, uint8_t* __restrict__ oq,
    uint8_t* __restrict__ cache, const int64_t* __restrict__ slots, const float* __restrict__ qs,
    const float* __restrict__ ks, int rows, int64_t qkv_stride, int64_t cbs, int64_t chs, int64_t cts,
    int page_shift, int qh, int heads, uint64_t heads_magic, float eps) {
    const int lane = threadIdx.x & 31, l = lane & 15, half = lane >> 4, warp = threadIdx.x >> 5;
    const int rbase = blk * ROWS_PER_BLOCK + (warp * 2 + half) * U;
    const int dlo = 2 * l, dhi = 32 + 2 * l, dpl = 64 + 12 * l;  // element offsets in the row

    uint32_t rlo[U], rhi[U]; uint2 p0[U], p1[U], p2[U]; uint32_t cw[U], sw[U];
    int t[U], h[U]; int64_t ps[U], sl[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {  // stage 1: independent loads
        const int r = min(rbase + u, rows - 1);  // tail: re-read the last row (math only, store skipped)
        t[u] = int((uint64_t(uint32_t(r)) * heads_magic) >> 40); h[u] = r - t[u] * heads;
        {
            const __nv_bfloat16* row = qkv + int64_t(t[u]) * qkv_stride + h[u] * D;
            rlo[u] = __ldcs(reinterpret_cast<const unsigned int*>(row + dlo));
            rhi[u] = __ldcs(reinterpret_cast<const unsigned int*>(row + dhi));
            const uint2* pl = reinterpret_cast<const uint2*>(row + dpl);
            p0[u] = __ldcs(pl); p1[u] = __ldcs(pl + 1); p2[u] = __ldcs(pl + 2);
            ps[u] = __ldg(pos + t[u]);
            if (h[u] >= qh) sl[u] = __ldg(slots + t[u]);
        }
    }
    uint32_t wq[8], wk[8];  // bf16x2: [0] lo pair, [1] hi pair, [2..7] plain
    {
        wq[0] = __ldg(reinterpret_cast<const unsigned int*>(qw + dlo)); wq[1] = __ldg(reinterpret_cast<const unsigned int*>(qw + dhi));
        wk[0] = __ldg(reinterpret_cast<const unsigned int*>(kw + dlo)); wk[1] = __ldg(reinterpret_cast<const unsigned int*>(kw + dhi));
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const uint2 a = __ldg(reinterpret_cast<const uint2*>(qw + dpl) + j), b = __ldg(reinterpret_cast<const uint2*>(kw + dpl) + j);
            wq[2 + 2 * j] = a.x; wq[3 + 2 * j] = a.y; wk[2 + 2 * j] = b.x; wk[3 + 2 * j] = b.y;
        }
    }
    const float sq = __ldg(qs), sk = __ldg(ks);
    const float aq = fabsf(sq), ak = fabsf(sk);
    const bool fast = aq >= 1.17549435e-38f && aq <= 8.507059e37f && ak >= 1.17549435e-38f && ak <= 8.507059e37f;
    const float iq = rcp_approx(sq), ik = rcp_approx(sk);
    {
#pragma unroll
        for (int u = 0; u < U; ++u)  // stage 2: cos/sin pair (depends on pos)
            {
                cw[u] = __ldg(reinterpret_cast<const unsigned int*>(cs + ps[u] * 64 + dlo));
                sw[u] = __ldg(reinterpret_cast<const unsigned int*>(cs + ps[u] * 64 + 32 + dlo));
            }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {  // stage 3: math + stores
        const bool live = rbase + u < rows;
        const bool is_q = h[u] < qh;
        const uint32_t raw[8] = {rlo[u], rhi[u], p0[u].x, p0[u].y, p1[u].x, p1[u].y, p2[u].x, p2[u].y};
        float v[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[2 * i] = lo16(raw[i]); v[2 * i + 1] = hi16(raw[i]); }
        {
            float2 acc = make_float2(0.f, 0.f);
#pragma unroll
            for (int i = 0; i < 16; i += 2) { const float2 p = make_float2(v[i], v[i + 1]); acc = __ffma2_rn(p, p, acc); }
            float ss = __fadd_rn(acc.x, acc.y);
#pragma unroll
            for (int o = 8; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
            const float inv = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / float(D)), eps));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                // bfr(bfr(v * inv) * w): one bf16x2 multiply rounds identically (bf16 x bf16 is exact in fp32)
                const float2 xs = __fmul2_rn(make_float2(v[2 * i], v[2 * i + 1]), make_float2(inv, inv));
                const uint32_t xa = bf2(xs.x, xs.y);
                const uint32_t w = is_q ? wq[i] : wk[i];
                __nv_bfloat162 m = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&xa), *reinterpret_cast<const __nv_bfloat162*>(&w));
                const uint32_t mu = *reinterpret_cast<uint32_t*>(&m);
                v[2 * i] = lo16(mu); v[2 * i + 1] = hi16(mu);
            }
        }
        {
            const float c0 = lo16(cw[u]), c1 = hi16(cw[u]), s0 = lo16(sw[u]), s1 = hi16(sw[u]);
            const float2 A = make_float2(v[0], v[1]), B = make_float2(v[2], v[3]);  // dims (2l+i), (32+2l+i)
            const float2 C = make_float2(c0, c1), S = make_float2(s0, s1);
            const float2 ac = __fmul2_rn(A, C), bs = __fmul2_rn(B, S), bc = __fmul2_rn(B, C), as = __fmul2_rn(A, S);
            v[0] = __bfloat162float(__float2bfloat16_rn(__fsub_rn(ac.x, bs.x)));
            v[1] = __bfloat162float(__float2bfloat16_rn(__fsub_rn(ac.y, bs.y)));
            v[2] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(bc.x, as.x)));
            v[3] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(bc.y, as.y)));
        }
        {
            if (fast) {
                const float r = is_q ? iq : ik;
#pragma unroll
                for (int i = 0; i < 16; i += 2) { const float2 q = __fmul2_rn(make_float2(v[i], v[i + 1]), make_float2(r, r)); v[i] = q.x; v[i + 1] = q.y; }
            } else {
                const float s = is_q ? sq : sk;
#pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = div_full(v[i], s);
            }
        }
        if (!live) continue;
        uint8_t* dst;
        if (is_q) {
            dst = oq + (int64_t(t[u]) * qh + h[u]) * D;
        } else {
            if (sl[u] < 0) continue;
            const int64_t slot = sl[u];
            dst = cache + (slot >> page_shift) * cbs + (slot & ((int64_t(1) << page_shift) - 1)) * cts + int64_t(h[u] - qh) * chs;
        }
        *reinterpret_cast<uint16_t*>(dst + dlo) = uint16_t(fp8x2(v[0], v[1]));
        *reinterpret_cast<uint16_t*>(dst + dhi) = uint16_t(fp8x2(v[2], v[3]));
        uint32_t* pd = reinterpret_cast<uint32_t*>(dst + dpl);
#pragma unroll
        for (int j = 0; j < 3; ++j) pd[j] = fp8x2(v[4 + 4 * j], v[5 + 4 * j]) | (fp8x2(v[6 + 4 * j], v[7 + 4 * j]) << 16);
    }
}
}  // namespace c6


namespace f1 {
struct QkArgs {
    const __nv_bfloat16* qkv; const __nv_bfloat16* qw; const __nv_bfloat16* kw; const int64_t* pos; const __nv_bfloat16* cs;
    uint8_t* oq; uint8_t* cache; const int64_t* slots; const float* qs; const float* ks;
    int rows; int64_t qkv_stride, cbs, chs, cts; int page_shift, qh, heads; uint64_t heads_magic; float eps;
};
__global__ void __launch_bounds__(c6::WARPS * 32) fused_kernel(const QkArgs a, const idxk::IdxParams p, const int2* imap,
                                                             const int* ioff, int nidx) {
    if (int(blockIdx.x) < nidx) {
        idxk::idx_compress_block(p, imap, ioff, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31);
        return;
    }
    c6::qk_body(blockIdx.x - nidx, a.qkv, a.qw, a.kw, a.pos, a.cs, a.oq, a.cache, a.slots, a.qs, a.ks, a.rows,
                   a.qkv_stride, a.cbs, a.chs, a.cts, a.page_shift, a.qh, a.heads, a.heads_magic, a.eps);
}
}  // namespace f1

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void prologue(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, torch::Tensor pos, torch::Tensor cs,
              torch::Tensor oq, torch::Tensor cache, torch::Tensor slots, torch::Tensor qs, torch::Tensor ks,
              int64_t qh, int64_t kvh, double eps,
              int64_t idx_col, torch::Tensor gamma, torch::Tensor u, torch::Tensor irope, torch::Tensor cu,
              torch::Tensor past, torch::Tensor rid, torch::Tensor ptab, torch::Tensor ring, torch::Tensor ki,
              torch::Tensor kis, int64_t bpp, double ieps, torch::Tensor imap, torch::Tensor ioff, bool do_main, bool do_index) {
    TORCH_CHECK(qkv.size(1) >= (qh + kvh) * c6::D && qkv.stride(1) == 1, "qkv [M, (Hq+Hkv)*256 + ...] bf16");
    TORCH_CHECK(cs.size(1) == 64, "cos/sin cache [pos, 64] (rope 64)");
    const int64_t m = qkv.size(0), heads = qh + kvh, rows = m * heads;
    TORCH_CHECK(rows < (int64_t(1) << 30) && heads < 1024, "row index int32, heads < 1024");
    const int page = int(cache.size(2)); TORCH_CHECK(page > 0 && (page & (page - 1)) == 0, "page size power of two");
    f1::QkArgs a{reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr()),
                 reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr()), pos.data_ptr<int64_t>(),
                 reinterpret_cast<const __nv_bfloat16*>(cs.data_ptr()), reinterpret_cast<uint8_t*>(oq.data_ptr()),
                 reinterpret_cast<uint8_t*>(cache.data_ptr()), slots.data_ptr<int64_t>(), qs.data_ptr<float>(), ks.data_ptr<float>(),
                 int(rows), qkv.stride(0), cache.stride(0), cache.stride(1), cache.stride(2), __builtin_ctz(page), int(qh),
                 int(heads), (uint64_t(1) << 40) / uint64_t(heads) + 1, float(eps)};
    TORCH_CHECK(qkv.stride(0) % 4 == 0 && idx_col % 4 == 0, "8-B aligned index-K rows needed");
    TORCH_CHECK(ring.is_contiguous() && ki.is_contiguous() && kis.is_contiguous() && irope.is_contiguous(), "layout");
    TORCH_CHECK(ring.size(-1) == idxk::IDIM && ring.size(-2) == 32, "ring [n, 32, 128]");
    idxk::IdxParams p{};
    p.qkv = a.qkv; p.qkv_stride = qkv.stride(0); p.idx_col = int(idx_col);
    p.gamma = reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr()); p.u = reinterpret_cast<const __nv_bfloat16*>(u.data_ptr());
    p.irope = irope.data_ptr<float>(); p.cu = cu.data_ptr<int>(); p.past = past.data_ptr<int>(); p.rid = rid.data_ptr<int>();
    p.ptab = ptab.data_ptr<int>(); p.ptab_pitch = ptab.stride(0); p.bpp = int(bpp);
    p.ring = reinterpret_cast<__nv_bfloat16*>(ring.data_ptr());
    p.ki = reinterpret_cast<uint8_t*>(ki.data_ptr()); p.kis = reinterpret_cast<uint8_t*>(kis.data_ptr());
    p.eps = float(ieps); p.sm_scale = 1.0f / sqrtf(float(idxk::IDIM));
    TORCH_CHECK(imap.is_contiguous() && imap.scalar_type() == torch::kInt32 && (imap.numel() == 0 || imap.size(1) == 2), "imap [nidx, 2] int32");
    TORCH_CHECK(ioff.is_contiguous() && ioff.numel() == cu.numel(), "ioff [nreq + 1] int32");
    const int nreq = do_index ? int(imap.size(0)) : 0;  // index blocks (host map)
    const int main_blocks = do_main ? int((rows + c6::ROWS_PER_BLOCK - 1) / c6::ROWS_PER_BLOCK) : 0;
    if (nreq + main_blocks == 0) return;
    f1::fused_kernel<<<nreq + main_blocks, c6::WARPS * 32, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        a, p, reinterpret_cast<const int2*>(imap.data_ptr<int>()), ioff.data_ptr<int>(), nreq);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("prologue", &prologue); }
