#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "mainloop.cuh"
#include "dense_select.cuh"
#include "warp_select.cuh"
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
#ifdef STREAM_TRACE
    unsigned long long *trace, *merge_trace;
#endif
};
namespace {
// Task order traverses query tiles inside a context chunk. A CTA can retain
// a complete ring of key tiles across successive query tiles of one request.
template <int R, int G> struct TileScheduler {
    static constexpr int kNumPagesPerSplit = 2 * G;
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
            int pages_now = (last / 4 + 63) / 64;
            task.kv_shared_with_prev =
                (page_base == req * shape.pages && split == prior_split &&
                 task.num_kv_splits == prior_count &&
                 (live_pages == pages_now ||
                  min(live_pages, pages_now) >= (split + task.num_kv_splits) * kNumPagesPerSplit));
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
        int page = task.kv_token_base / 64 + split * kNumPagesPerSplit + (threadIdx.x % 32);
        // A negative TMA coordinate performs zero fill without a cache read.
        int phys = page < live_pages ? table[page_base + page] : -1;
#pragma unroll
        for (int i = 0; i < kNumPagesPerSplit; ++i)
            coords[i] = __shfl_sync(~0u, phys, i);
    }
};

template <int R, int G, int Stages>
__global__ __launch_bounds__(128 * (1 + G), 1) void score(Shape s, const int *ends, const int *table,
                                                          unsigned *ranks,
                                                          const __grid_constant__ CUtensorMap q,
                                                          const __grid_constant__ CUtensorMap qs,
                                                          const __grid_constant__ CUtensorMap k,
                                                          const __grid_constant__ CUtensorMap ks) {
    auto scheduler = [&](unsigned sm) { return TileScheduler<R, G>{s, ends, table, int(sm)}; };
    deep_gemm::stream_block_scores<16, 128, R, G * 128, 16 * R, 2, Stages, G, 128, 128 * G,
                                   cutlass::float_e2m1_t>(s.groups, ranks, q, qs, k, ks, scheduler);
}

template <int T, int Items>
__global__ void merge(const uint4 *p, const int *ends, int *out, int stride,
                      unsigned long long *stamps) {
#ifdef STREAM_TRACE
    constexpr bool Trace = true;
#else
    constexpr bool Trace = false;
#endif
    dense_indexer::select_planes<T, Items, Trace>(p, ends, out, stride, stamps, blockIdx.x);
}

template <int W>
__global__ void __launch_bounds__(W * 32) merge_warps(const unsigned short *p, const int *ends, int *out, int stride,
                                                     int rows) {
    __shared__ warp_select::Warp ws[W];
    int w = threadIdx.x >> 5, row = blockIdx.x * W + w;
    if (row < rows)
        warp_select::select_row(ws[w], p, ends, out, stride, row);
}

template <int R, int G, int Stages>
int launch(Shape s, const int *ends, const int *table, unsigned *ranks, CUtensorMap *m, cudaStream_t st,
           bool prepare) {
    constexpr int bytes =
        sizeof(deep_gemm::layout::MQALogitsSharedStorage<16, 128, R, G * 128, 16 * R, 2, Stages, G,
                                                         cutlass::float_e2m1_t>);
    auto kernel = score<R, G, Stages>;
    if (prepare)
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    kernel<<<s.sms, 128 * (G + 1), bytes, st>>>(s, ends, table, ranks, m[0], m[1], m[2], m[3]);
    return cudaGetLastError();
}
} // namespace
__global__ void enumerate_all_blocks(const int *ends, int *out) {
    int row = blockIdx.x, id = threadIdx.x;
    out[size_t(row) * 128 + id] = id < (ends[row] + 15) / 16 ? id : -1;
}

extern "C" int stream_maps(CUtensorMap *m, void *q, void *qs, void *k, int rows, int np, int tile) {
    for (int i = 0; i < 4; ++i) {
        bool fp4 = i % 2 == 0;
        cuuint64_t dims[3] = {128, unsigned(rows * 16), 1}, strides[2] = {64, 4352};
        cuuint32_t box[3] = {128, unsigned(tile * 16), 1}, elem[3] = {1, 1, 1};
        void *base = q;
        if (i == 1) {
            base = qs;
            dims[0] = 16;
            dims[1] = rows;
            box[0] = 16;
            box[1] = tile;
        }
        if (i == 2) {
            base = k;
            dims[1] = 64;
            dims[2] = np;
            box[1] = 64;
        }
        if (i == 3) {
            base = static_cast<char *>(k) + 4096;
            dims[0] = 64;
            dims[1] = np;
            strides[0] = 4352;
            box[0] = 64;
            box[1] = 1;
        }
        auto rc = cuTensorMapEncodeTiled(
            &m[i], fp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B : CU_TENSOR_MAP_DATA_TYPE_UINT32,
            i == 2 ? 3 : 2, base, dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
            fp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (rc)
            return rc;
    }
    return 0;
}
extern "C" int stream_launch(Shape *shape, int tile, int variant, const int *ends, const int *table,
                             unsigned *ranks, int *out, CUtensorMap *m, cudaStream_t st, int phase) {
    Shape s = *shape;
    if (s.groups == 0) {
        if (phase < 0)
            return cudaSuccess;
        enumerate_all_blocks<<<s.batch * s.rows, 128, 0, st>>>(ends, out);
        return cudaGetLastError();
    }
    if (phase != 2) {
        int rc;
#define ISSUE(R, G, S) launch<R, G, S>(s, ends, table, ranks, m, st, phase < 0)
        switch (tile) {
        case 9:
            rc = variant == 1 ? ISSUE(9, 2, 8) : ISSUE(9, 3, 5);
            break;
        case 8:
            rc = variant == 1 ? ISSUE(8, 2, 8) : ISSUE(8, 3, 8);
            break;
        default:
            return cudaErrorInvalidValue;
        }
#undef ISSUE
        if (rc || phase != 0)
            return rc;
    }
    int n = s.batch * s.rows, groups = s.groups;
    auto p = reinterpret_cast<const uint4 *>(ranks);
    dim3 grid(n);
#ifdef STREAM_TRACE
    auto stamps = s.merge_trace;
#else
    unsigned long long *stamps = nullptr;
#endif
#if !defined(STREAM_TRACE) && !defined(MERGE_PLANES)
    // One warp per row wins once rows are long and there are enough rows to fill the SMs with
    // warps; short rows and decode keep the CTA-per-row bit-plane select.
#ifndef MERGE_WARP_ALWAYS
    if (n >= MERGE_WARP_MIN_ROWS && groups > MERGE_WARP_MIN_GROUPS)
#endif
    {
    merge_warps<MERGE_WARPS><<<(n + MERGE_WARPS - 1) / MERGE_WARPS, MERGE_WARPS * 32, 0, st>>>(
        reinterpret_cast<const unsigned short *>(ranks), ends, out, groups * 32, n);
    return cudaGetLastError();
    }
#endif
    if (s.groups <= 256)
        merge<256, 1><<<grid, 256, 0, st>>>(p, ends, out, groups * 32, stamps);
    else if (s.groups <= 512)
        merge<256, 2><<<grid, 256, 0, st>>>(p, ends, out, groups * 32, stamps);
    else if (s.groups <= 1024)
        merge<512, 2><<<grid, 512, 0, st>>>(p, ends, out, groups * 32, stamps);
    else
        merge<1024, 2><<<grid, 1024, 0, st>>>(p, ends, out, groups * 32, stamps);
    return cudaGetLastError();
}
