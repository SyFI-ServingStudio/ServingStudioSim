// Persistent block indexer on the official MSA v2 Q4KV4 index cache (see mainloop.cuh):
// NVFP4 Q quantization of the BF16 index Q, one persistent scoring grid writing FP32
// ranks, and one exact top-128 selection launch.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "mainloop.cuh"
#include "select.cuh"
#ifndef MERGE_WARP_MIN_ROWS
#define MERGE_WARP_MIN_ROWS 2048
#endif
#ifndef MERGE_WARP_MIN_GROUPS
#define MERGE_WARP_MIN_GROUPS 512
#endif
#ifndef MERGE_WARPS
#define MERGE_WARPS 4
#endif

struct Shape {
    int batch, rows, groups, pages, chunk, sms;
};

namespace {
// Task order traverses query tiles inside a context chunk, so a CTA can retain a complete
// ring of key tiles across successive query tiles of one request. 32-key (128-token) pages.
template <int R, int G> struct TileScheduler {
    static constexpr int kNumPagesPerSplit = 4 * G;
    Shape shape;
    const int *ends, *table;
    int cursor, page_base = -1, live_pages = 0, prior_split = -1, prior_count = -1;
    __device__ bool next_q_block(deep_gemm::sched::MQALogitsTask &task) {
        int row_tiles = (shape.rows + R - 1) / R;
        int chunks = (shape.groups + G * shape.chunk - 1) / (G * shape.chunk);
        while (cursor < shape.batch * row_tiles * chunks) {
            int task_id = cursor;
            cursor += gridDim.x;
            int req = task_id / (row_tiles * chunks), tile = task_id % row_tiles;
            int split = task_id / row_tiles % chunks * shape.chunk;
            int row = tile * R, count = min(R, shape.rows - row);
            int last = ends[req * shape.rows + row + count - 1];
            int splits = (last + 512 * G - 1) / (512 * G);
            if (split >= splits)
                continue;
            task.q_token_base = req * shape.rows + row;
            task.num_q_tokens = count;
            task.kv_token_base = split * G * 128;
            task.num_kv_splits = min(shape.chunk, splits - split);
            int pages_now = (last / 4 + 31) / 32;
            task.kv_shared_with_prev =
                (page_base == req * shape.pages && split == prior_split && task.num_kv_splits == prior_count &&
                 (live_pages == pages_now ||
                  min(live_pages, pages_now) >= (split + int(task.num_kv_splits)) * kNumPagesPerSplit));
            prior_split = split;
            prior_count = task.num_kv_splits;
            page_base = req * shape.pages;
            live_pages = pages_now;
            return true;
        }
        return false;
    }
    __device__ bool next_q_block(deep_gemm::sched::MQALogitsTask &task, unsigned *end) {
        if (!next_q_block(task))
            return false;
#pragma unroll
        for (int i = 0; i < R; ++i)
            end[i] = ends[task.q_token_base + min(unsigned(i), task.num_q_tokens - 1)];
        return true;
    }
    __device__ void get_kv_page_coords(const deep_gemm::sched::MQALogitsTask &task, unsigned split,
                                       int (&coords)[kNumPagesPerSplit]) {
        int page = task.kv_token_base / 32 + split * kNumPagesPerSplit + (threadIdx.x % 32);
        // A negative TMA coordinate performs zero fill without a cache read.
        int phys = page < live_pages ? table[page_base + page] : -1;
#pragma unroll
        for (int i = 0; i < kNumPagesPerSplit; ++i)
            coords[i] = __shfl_sync(~0u, phys, i);
    }
};

template <int R, int G, int Stages>
__global__ __launch_bounds__(128 * (1 + G), 1) void score(Shape s, const int *ends, const int *table, uint16_t *ranks,
                                                          float scale, const __grid_constant__ CUtensorMap q,
                                                          const __grid_constant__ CUtensorMap qs,
                                                          const __grid_constant__ CUtensorMap k,
                                                          const __grid_constant__ CUtensorMap ks) {
    auto scheduler = [&](unsigned sm) { return TileScheduler<R, G>{s, ends, table, int(sm)}; };
    q4_indexer::stream_q4_scores<R, G * 128, 2, Stages>(s.groups, s.batch * s.rows, scale, ranks, q, qs, k, ks,
                                                        scheduler);
}

template <int R, int G, int Stages> constexpr int smem_bytes() {
    constexpr uint32_t N = (R * 16 + 7) / 8 * 8;
    return sizeof(q4_indexer::SharedStorage<128, R, G * 128, N, 2, Stages, G>);
}

template <int T, int Items>
__global__ void __launch_bounds__(T) merge(const uint4 *p, const int *ends, int *out, int groups) {
    q4_select::select_planes<T, Items>(p, ends, out, groups, blockIdx.x);
}

template <int W>
__global__ void __launch_bounds__(W * 32) merge_warps(const unsigned short *p, const int *ends, int *out, int groups,
                                                      int rows) {
    __shared__ q4_select::Warp ws[W];
    int w = threadIdx.x >> 5, row = blockIdx.x * W + w;
    if (row < rows)
        q4_select::select_row(ws[w], p, ends, out, groups, row);
}

template <int R, int G, int Stages>
int launch(Shape s, const int *ends, const int *table, uint16_t *ranks, float scale, CUtensorMap *m, cudaStream_t st,
           bool prepare) {
    constexpr int bytes = smem_bytes<R, G, Stages>();
    auto kernel = score<R, G, Stages>;
    if (prepare)
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    kernel<<<s.sms, 128 * (G + 1), bytes, st>>>(s, ends, table, ranks, scale, m[0], m[1], m[2], m[3]);
    return cudaGetLastError();
}

// The official Q4KV4 index-Q quantization (sglang's _quantize_nvfp4 with global scale 1),
// instruction by instruction as inference/msa_v2/indexer/common/nvfp4_quant.py: per group of
// 16 BF16 values, scale = cvt.rn.satfinite.e4m3(peak * rcp.approx(6)), codes =
// cvt.rn.satfinite.e2m1x2(x * rcp.approx(scale)) (0 for an all-zero group).
__device__ __forceinline__ void quantize_group16(const uint4 (&v)[2], unsigned &lo, unsigned &hi, unsigned &sb) {
    asm("{\n\t"
        ".reg .b32 w<16>;\n\t"
        ".reg .f32 x<16>, y<16>, peak, rcp6, s, sf, inv;\n\t"
        ".reg .b16 sb16, sh;\n\t"
        ".reg .b32 sbits16, cv;\n\t"
        ".reg .b8 c<8>;\n\t"
        ".reg .pred nz;\n\t"
        "shl.b32 w0, %3, 16;\n\t and.b32 w1, %3, 0xffff0000;\n\t"
        "shl.b32 w2, %4, 16;\n\t and.b32 w3, %4, 0xffff0000;\n\t"
        "shl.b32 w4, %5, 16;\n\t and.b32 w5, %5, 0xffff0000;\n\t"
        "shl.b32 w6, %6, 16;\n\t and.b32 w7, %6, 0xffff0000;\n\t"
        "shl.b32 w8, %7, 16;\n\t and.b32 w9, %7, 0xffff0000;\n\t"
        "shl.b32 w10, %8, 16;\n\t and.b32 w11, %8, 0xffff0000;\n\t"
        "shl.b32 w12, %9, 16;\n\t and.b32 w13, %9, 0xffff0000;\n\t"
        "shl.b32 w14, %10, 16;\n\t and.b32 w15, %10, 0xffff0000;\n\t"
        "mov.b32 x0, w0;\n\t mov.b32 x1, w1;\n\t mov.b32 x2, w2;\n\t mov.b32 x3, w3;\n\t"
        "mov.b32 x4, w4;\n\t mov.b32 x5, w5;\n\t mov.b32 x6, w6;\n\t mov.b32 x7, w7;\n\t"
        "mov.b32 x8, w8;\n\t mov.b32 x9, w9;\n\t mov.b32 x10, w10;\n\t mov.b32 x11, w11;\n\t"
        "mov.b32 x12, w12;\n\t mov.b32 x13, w13;\n\t mov.b32 x14, w14;\n\t mov.b32 x15, w15;\n\t"
        "abs.f32 peak, x0;\n\t"
        "abs.f32 y1, x1;\n\t max.f32 peak, peak, y1;\n\t abs.f32 y2, x2;\n\t max.f32 peak, peak, y2;\n\t"
        "abs.f32 y3, x3;\n\t max.f32 peak, peak, y3;\n\t abs.f32 y4, x4;\n\t max.f32 peak, peak, y4;\n\t"
        "abs.f32 y5, x5;\n\t max.f32 peak, peak, y5;\n\t abs.f32 y6, x6;\n\t max.f32 peak, peak, y6;\n\t"
        "abs.f32 y7, x7;\n\t max.f32 peak, peak, y7;\n\t abs.f32 y8, x8;\n\t max.f32 peak, peak, y8;\n\t"
        "abs.f32 y9, x9;\n\t max.f32 peak, peak, y9;\n\t abs.f32 y10, x10;\n\t max.f32 peak, peak, y10;\n\t"
        "abs.f32 y11, x11;\n\t max.f32 peak, peak, y11;\n\t abs.f32 y12, x12;\n\t max.f32 peak, peak, y12;\n\t"
        "abs.f32 y13, x13;\n\t max.f32 peak, peak, y13;\n\t abs.f32 y14, x14;\n\t max.f32 peak, peak, y14;\n\t"
        "abs.f32 y15, x15;\n\t max.f32 peak, peak, y15;\n\t"
        "mov.f32 rcp6, 0f40C00000;\n\t"
        "rcp.approx.ftz.f32 rcp6, rcp6;\n\t"
        "mul.rn.f32 s, peak, rcp6;\n\t"
        "mov.f32 sf, 0f00000000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 sb16, sf, s;\n\t"
        "cvt.u32.u16 sbits16, sb16;\n\t"
        "and.b32 %2, sbits16, 0xff;\n\t"
        "cvt.rn.f16x2.e4m3x2 cv, sb16;\n\t"
        "mov.b32 {sh, _}, cv;\n\t"
        "cvt.f32.f16 sf, sh;\n\t"
        "rcp.approx.ftz.f32 inv, sf;\n\t"
        "setp.ne.f32 nz, peak, 0f00000000;\n\t"
        "selp.f32 inv, inv, 0f00000000, nz;\n\t"
        "mul.rn.f32 y0, x0, inv;\n\t mul.rn.f32 y1, x1, inv;\n\t mul.rn.f32 y2, x2, inv;\n\t"
        "mul.rn.f32 y3, x3, inv;\n\t mul.rn.f32 y4, x4, inv;\n\t mul.rn.f32 y5, x5, inv;\n\t"
        "mul.rn.f32 y6, x6, inv;\n\t mul.rn.f32 y7, x7, inv;\n\t mul.rn.f32 y8, x8, inv;\n\t"
        "mul.rn.f32 y9, x9, inv;\n\t mul.rn.f32 y10, x10, inv;\n\t mul.rn.f32 y11, x11, inv;\n\t"
        "mul.rn.f32 y12, x12, inv;\n\t mul.rn.f32 y13, x13, inv;\n\t mul.rn.f32 y14, x14, inv;\n\t"
        "mul.rn.f32 y15, x15, inv;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 c0, y1, y0;\n\t cvt.rn.satfinite.e2m1x2.f32 c1, y3, y2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 c2, y5, y4;\n\t cvt.rn.satfinite.e2m1x2.f32 c3, y7, y6;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 c4, y9, y8;\n\t cvt.rn.satfinite.e2m1x2.f32 c5, y11, y10;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 c6, y13, y12;\n\t cvt.rn.satfinite.e2m1x2.f32 c7, y15, y14;\n\t"
        "mov.b32 %0, {c0, c1, c2, c3};\n\t"
        "mov.b32 %1, {c4, c5, c6, c7};\n\t"
        "}\n"
        : "=r"(lo), "=r"(hi), "=r"(sb)
        : "r"(v[0].x), "r"(v[0].y), "r"(v[0].z), "r"(v[0].w), "r"(v[1].x), "r"(v[1].y), "r"(v[1].z), "r"(v[1].w));
}

// One thread per 16-value group: codes [heads, 64] bytes; scales [2, heads] words, K step
// s of a head = its groups 4 s .. 4 s + 3 (byte j = group 4 s + j).
__global__ void __launch_bounds__(256) quantize_q(const uint4 *q, uint2 *codes, unsigned *scales, int heads) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = g < heads * 8;
    uint4 v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (live) {
        v[0] = __ldg(q + 2 * g);
        v[1] = __ldg(q + 2 * g + 1);
    }
    unsigned lo, hi, sb;
    quantize_group16(v, lo, hi, sb);
    // Lanes 4 j .. 4 j + 3 hold the four scales of one (head, step): heads * 8 is a multiple of 32.
    const int lane = threadIdx.x & 31, base = lane & ~3;
    unsigned word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        word |= __shfl_sync(~0u, sb, base + j) << (8 * j);
    if (live) {
        codes[g] = make_uint2(lo, hi);
        if ((lane & 3) == 0) {
            const int head = g / 8, step = (g / 4) & 1;
            scales[size_t(step) * heads + head] = word;
        }
    }
}
} // namespace

__global__ void enumerate_all_blocks(const int *ends, int *out) {
    int row = blockIdx.x, id = threadIdx.x;
    out[size_t(row) * 128 + id] = id < (ends[row] + 15) / 16 ? id : -1;
}

// Tensor maps: Q codes [rows * 16, 64 B], Q scales [2 * rows, 16 words], K codes
// [pages, 32 keys, 64 B] (page stride k_page_bytes), K scales [2 * pages, 32 words]
// (page stride 256 B: steps of a page are consecutive rows).
extern "C" int q4_maps(CUtensorMap *m, void *q, void *qs, void *k, void *ks, int rows, int np, int k_page_bytes,
                       int tile) {
    cuuint32_t elem[3] = {1, 1, 1};
    CUresult rc;
    {
        cuuint64_t dims[2] = {128, cuuint64_t(rows) * 16}, strides[1] = {64};
        cuuint32_t box[2] = {128, cuuint32_t(tile) * 16};
        rc = cuTensorMapEncodeTiled(&m[0], CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, 2, q, dims, strides, box, elem,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (rc)
            return rc;
    }
    {
        cuuint64_t dims[2] = {16, cuuint64_t(rows) * 2}, strides[1] = {64};
        cuuint32_t box[2] = {16, cuuint32_t(tile)};
        rc = cuTensorMapEncodeTiled(&m[1], CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, qs, dims, strides, box, elem,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (rc)
            return rc;
    }
    {
        cuuint64_t dims[3] = {128, 32, cuuint64_t(np)}, strides[2] = {64, cuuint64_t(k_page_bytes)};
        cuuint32_t box[3] = {128, 32, 1};
        rc = cuTensorMapEncodeTiled(&m[2], CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, 3, k, dims, strides, box, elem,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (rc)
            return rc;
    }
    {
        cuuint64_t dims[2] = {32, cuuint64_t(np) * 2}, strides[1] = {128};
        cuuint32_t box[2] = {32, 1};
        rc = cuTensorMapEncodeTiled(&m[3], CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, ks, dims, strides, box, elem,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (rc)
            return rc;
    }
    return 0;
}

// phase: -1 prepare (no launch), 0 the whole selection, 1 quantization + scoring only,
// 2 selection only, 3 quantization only (diagnostics).
extern "C" int q4_launch(Shape *shape, int tile, int variant, const void *q_bf16, void *q_codes, unsigned *q_scales,
                         const int *ends, const int *table, uint16_t *ranks, int *out, float scale, CUtensorMap *m,
                         cudaStream_t st, int phase) {
    Shape s = *shape;
    const int n = s.batch * s.rows;
    if (s.groups == 0) {
        if (phase < 0)
            return cudaSuccess;
        enumerate_all_blocks<<<n, 128, 0, st>>>(ends, out);
        return cudaGetLastError();
    }
    if (phase != 2) {
        if (phase >= 0) {
            const int heads = n * 16;
            quantize_q<<<(heads * 8 + 255) / 256, 256, 0, st>>>(static_cast<const uint4 *>(q_bf16),
                                                                 static_cast<uint2 *>(q_codes), q_scales, heads);
            if (int rc = cudaGetLastError())
                return rc;
            if (phase == 3)
                return cudaSuccess;
        }
        int rc;
#define ISSUE(R, G, S) launch<R, G, S>(s, ends, table, ranks, scale, m, st, phase < 0)
        // TMEM: accumulators R*16 x G stages + two K steps of Q and K scales per stage <= 512 columns.
        switch (tile * 10 + variant) {
        case 91: rc = ISSUE(9, 2, 8); break;
        case 92: rc = ISSUE(9, 3, 2); break;
        case 81: rc = ISSUE(8, 2, 8); break;
        case 82: rc = ISSUE(8, 3, 4); break;
        default: return cudaErrorInvalidValue;
        }
#undef ISSUE
        if (rc || phase != 0)
            return rc;
    }
    if (n >= MERGE_WARP_MIN_ROWS && s.groups > MERGE_WARP_MIN_GROUPS) {
        merge_warps<MERGE_WARPS><<<(n + MERGE_WARPS - 1) / MERGE_WARPS, MERGE_WARPS * 32, 0, st>>>(
            reinterpret_cast<const unsigned short *>(ranks), ends, out, s.groups, n);
        return cudaGetLastError();
    }
    auto p = reinterpret_cast<const uint4 *>(ranks);
    if (s.groups <= 256)
        merge<256, 1><<<n, 256, 0, st>>>(p, ends, out, s.groups);
    else if (s.groups <= 512)
        merge<256, 2><<<n, 256, 0, st>>>(p, ends, out, s.groups);
    else if (s.groups <= 1024)
        merge<512, 2><<<n, 512, 0, st>>>(p, ends, out, s.groups);
    else
        merge<1024, 2><<<n, 1024, 0, st>>>(p, ends, out, s.groups);
    return cudaGetLastError();
}
