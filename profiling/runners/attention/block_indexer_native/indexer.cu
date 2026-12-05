// One persistent CTA scores a disjoint range of a request's compressed keys.
// Small decode batches can keep the entire scoring grid resident for a grid
// barrier and launch the exact per-row radix selection in the same kernel.
#include "score_tiles.cuh"
#include "select_blocks.cuh"
#include <cooperative_groups.h>

namespace block_indexer {
enum Mode { Automatic, Cooperative, Split };
struct Plan {
    int batch, rows, stride, table_stride, splits, merge_threads, mode, active_requests;
};

template <int T, bool Trace = false>
__device__ void select_row(ScoreArgs a, int *out, int row, unsigned long long *stamps) {
    auto p = reinterpret_cast<const uint4 *>(a.planes);
    int groups = (a.stride + 31) / 32;
    if (groups <= T)
        return select_planes<T, 1, Trace>(p, a.ends, out, a.stride, stamps, row);
    if (groups <= 2 * T || T * 2 >= 2048)
        return select_planes<T, 2, Trace>(p, a.ends, out, a.stride, stamps, row);
    if constexpr (T * 2 < 2048) {
        if (groups <= 4 * T || T * 4 >= 2048)
            return select_planes<T, 4, Trace>(p, a.ends, out, a.stride, stamps, row);
    }
    if constexpr (T * 4 < 2048) {
        if (groups <= 8 * T || T * 8 >= 2048)
            return select_planes<T, 8, Trace>(p, a.ends, out, a.stride, stamps, row);
    }
    if constexpr (T * 8 < 2048)
        select_planes<T, 16, Trace>(p, a.ends, out, a.stride, stamps, row);
}

template <int T, bool Trace, bool One>
__global__ __launch_bounds__(T) void merge(ScoreArgs a, int *out, unsigned long long *stamps) {
    if constexpr (One)
        select_planes<T, 1, Trace>(reinterpret_cast<const uint4 *>(a.planes), a.ends, out, a.stride,
                                   stamps, blockIdx.x);
    else
        select_planes<T, 2, Trace>(reinterpret_cast<const uint4 *>(a.planes), a.ends, out, a.stride,
                                   stamps, blockIdx.x);
}

__global__ void enumerate_blocks(const int *ends, int *out) {
    int row = blockIdx.x, id = threadIdx.x;
    out[size_t(row) * 128 + id] = id < (ends[row] + 15) / 16 ? id : -1;
}

template <int R> constexpr int Groups = (R + 2) / 3;
template <int R> constexpr int Threads = 128 * (1 + Groups<R>);
template <int R> constexpr int AccStages = R == 1 ? 3 : 1;
constexpr int KeyStages = 4;
constexpr int SharedBytes = KeyStages * 8192;

template <int R, int Stage, bool Trace, bool Coop, bool One = true>
__global__ __launch_bounds__(Threads<R>) void score(ScoreArgs a, const __grid_constant__ CUtensorMap k,
                                                    const __grid_constant__ CUtensorMap q, int *out,
                                                    unsigned long long *merge_trace) {
    // Cooperating CTAs can visit more than one request. Hold one tensor
    // memory allocation for their entire scoring phase.
    __shared__ unsigned persistent_tm;
    if constexpr (Coop) {
        if (threadIdx.x / 32 == 1) {
            allocate_tensor<tensor_columns<R, KeyStages, AccStages<R>>()>(persistent_tm);
        }
        __syncthreads();
        // A cooperative grid cannot oversubscribe the hardware. Reuse each
        // resident CTA for successive requests when the batch exceeds capacity.
        for (int req = blockIdx.y; req < a.batch; req += gridDim.y) {
            stream_scores<R, Groups<R>, KeyStages, AccStages<R>, Stage, Trace, true>(a, k, q, req,
                                                                                     persistent_tm);
            if (req + gridDim.y < a.batch)
                __syncthreads();
        }
    } else {
        stream_scores<R, Groups<R>, KeyStages, AccStages<R>, Stage, Trace>(a, k, q, blockIdx.y);
    }
    if constexpr (Coop) {
        if (threadIdx.x / 32 == 1) {
            free_tensor<tensor_columns<R, KeyStages, AccStages<R>>()>(persistent_tm);
        }
        cooperative_groups::this_grid().sync();
        if constexpr (Stage == 5) {
            int n = a.batch * R;
            for (int row = blockIdx.y * gridDim.x + blockIdx.x; row < n; row += gridDim.x * gridDim.y) {
                if constexpr (One)
                    select_planes<Threads<R>, 1, Trace>(reinterpret_cast<const uint4 *>(a.planes),
                                                        a.ends, out, a.stride, merge_trace, row);
                else
                    select_row<Threads<R>, Trace>(a, out, row, merge_trace);
                __syncthreads();
            }
        }
    }
}

template <int R> int prepare(Plan &p, int sms, int supports_cooperative) {
    constexpr int Columns = tensor_columns<R, KeyStages, AccStages<R>>();
    int resident = 0;
    auto kernel = (p.stride + 31) / 32 <= Threads<R> ? score<R, 5, false, true, true>
                                                     : score<R, 5, false, true, false>;
    auto rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, Threads<R>, SharedBytes);
    if (rc != cudaSuccess)
        return rc;
    int grid_cap = sms * min(resident, 512 / Columns);
    int tiles = (p.stride + 31) / 32;
    // One merge CTA per row after the grid barrier. In a larger batch the
    // separately scheduled merge can exploit additional waves and smaller CTAs.
    if (p.mode == Automatic)
        p.mode = supports_cooperative && p.batch * R <= grid_cap ? Cooperative : Split;
    int desired;
    if (p.mode == Cooperative) {
        if (!supports_cooperative || grid_cap < 1)
            return cudaErrorCooperativeLaunchTooLarge;
        p.active_requests = min(p.batch, grid_cap);
        desired = grid_cap / p.active_requests;
    } else {
        p.active_requests = p.batch;
        // A partially filled final wave leaves context splits uneven at large batches.
        // Two more waves reduce the largest range processed by one resident CTA.
        int waves = p.batch * R > 2 * sms ? 4 : 2;
        desired = max(1, (waves * sms) / p.batch);
    }
    p.splits = min(tiles, desired);
    p.merge_threads = 128;
    while (p.merge_threads < tiles && p.merge_threads < 1024)
        p.merge_threads *= 2;
    return cudaSuccess;
}

template <int R, int Stage, bool Trace>
int dispatch(Plan p, ScoreArgs a, CUtensorMap *k, CUtensorMap *q, int *out, cudaStream_t stream,
             unsigned long long *merge_trace) {
    dim3 grid(p.splits, p.active_requests);
    if (p.mode == Cooperative) {
        void *args[] = {&a, k, q, &out, &merge_trace};
        auto kernel = (p.stride + 31) / 32 <= Threads<R> ? score<R, Stage, Trace, true, true>
                                                         : score<R, Stage, Trace, true, false>;
        return cudaLaunchCooperativeKernel((const void *)kernel, grid, Threads<R>, args, SharedBytes,
                                           stream);
    }
    score<R, Stage, Trace, false>
        <<<grid, Threads<R>, SharedBytes, stream>>>(a, *k, *q, out, merge_trace);
    auto rc = cudaGetLastError();
    if constexpr (Stage == 5) {
        if (rc != cudaSuccess)
            return rc;
#define MERGE(t)                                                                                       \
    case t:                                                                                            \
        merge<t, Trace, true><<<p.batch * R, t, 0, stream>>>(a, out, merge_trace);                     \
        break;
        if ((p.stride + 31) / 32 > p.merge_threads)
            merge<1024, Trace, false><<<p.batch * R, 1024, 0, stream>>>(a, out, merge_trace);
        else
            switch (p.merge_threads) { MERGE(128) MERGE(256) MERGE(512) MERGE(1024) }
#undef MERGE
        rc = cudaGetLastError();
    }
    return rc;
}

template <int R>
int launch(Plan p, ScoreArgs a, CUtensorMap *k, CUtensorMap *q, int *out, cudaStream_t s, int stage,
           unsigned long long *merge_trace) {
#ifdef BLOCK_INDEXER_DIAGNOSTICS
    if constexpr (R == 1 || R == 9) {
#define STEP(j)                                                                                        \
    case j:                                                                                            \
        return dispatch<R, j, false>(p, a, k, q, out, s, merge_trace);
        switch (stage) {
        STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(7) STEP(8) case 6:
            return dispatch<R, 5, true>(p, a, k, q, out, s, merge_trace);
        }
#undef STEP
    }
#endif
    if (stage != 5)
        return cudaErrorInvalidValue;
    return dispatch<R, 5, false>(p, a, k, q, out, s, merge_trace);
}
} // namespace block_indexer

extern "C" int encode_map(CUtensorMap *map, void *ptr, uint64_t rows, int box) {
    cuuint64_t dims[2] = {64, rows}, strides[1] = {64};
    cuuint32_t tile[2] = {64, static_cast<unsigned>(box)}, elem[2] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, tile, elem,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

extern "C" int prepare_indexer(block_indexer::Plan *p, int device) {
    using namespace block_indexer;
    if (p->stride <= 128) {
        p->splits = 1;
        p->merge_threads = 128;
        return cudaSuccess;
    }
    int sms = 0, coop = 0;
    auto rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (rc != cudaSuccess)
        return rc;
    rc = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device);
    if (rc != cudaSuccess)
        return rc;
#define ROW(r)                                                                                         \
    case r:                                                                                            \
        return prepare<r>(*p, sms, coop);
    switch (p->rows) { ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7) ROW(8) ROW(9) }
#undef ROW
    return cudaErrorInvalidValue;
}

extern "C" int launch_indexer(block_indexer::Plan *p, CUtensorMap *k, CUtensorMap *q, const char *cache,
                              const unsigned *qs, const int *table, const int *ends, unsigned *planes,
                              int *out, cudaStream_t stream, int stage, unsigned long long *score_trace,
                              unsigned long long *merge_trace) {
    using namespace block_indexer;
    if (p->stride <= 128) {
        enumerate_blocks<<<p->batch * p->rows, 128, 0, stream>>>(ends, out);
        return cudaGetLastError();
    }
    if (stage == 6 && (!score_trace || !merge_trace))
        return cudaErrorInvalidValue;
    ScoreArgs a{cache, qs, table, ends, p->batch, p->stride, p->table_stride, score_trace, planes};
#define ROW(r)                                                                                         \
    case r:                                                                                            \
        return launch<r>(*p, a, k, q, out, stream, stage, merge_trace);
    switch (p->rows) { ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7) ROW(8) ROW(9) }
#undef ROW
    return cudaErrorInvalidValue;
}
