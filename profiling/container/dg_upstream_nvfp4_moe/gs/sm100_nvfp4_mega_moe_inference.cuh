// NVFP4 W4A4 port of upstream DeepGEMM 09e7d8e's `sm100_fp8_fp4_mega_moe_inference` (with the M4 port's
// multi-word L2 readiness masks and extra source slots) for MiniMax-M4 prefill.
//
// Kept from upstream: dispatch pull / ring / scheduler / L1->L2 per-K-block dependency / combine.
// Taken from sgl-deep-gemm 0.2.6's NVFP4 path (`sm100_fp8_fp4_mega_moe.cuh`, `nvfp4xnvfp4`):
//   - MMA `tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16` on packed E2M1 A and B
//     (byte-addressed smem, BLOCK_K = 256 elements = 128 bytes, UMMA_K = 64 elements)
//   - E4M3 SF per 16 elements, one uint32 (4 SFs) per row per 64-K chunk; UTCCP per chunk, then one MMA
//   - L1 epilogue: gate/up *= per-token x scale * per-expert w13 alpha, SwiGLU, * top-k weight * static
//     per-expert H input scale (1 / h_scale), per-16 E4M3 SF from a reciprocal LUT (no cross-warp amax),
//     E2M1 pack, SF bytes straight to global
//   - L2 epilogue: accumulator *= per-expert l2 alpha (w2 scale * h_scale) before the BF16 combine write
// Fused shared expert (`kNumSharedExperts > 0`, port_v1_shared): MXFP8 as in the released MiniMax-M4 checkpoint,
// on upstream's own FP8 path inside the same persistent launch: shared tasks (scheduled by upstream's scheduler,
// shared L1 before dispatch completes) load 128 FP8 elements per 128-byte stage with one UE8M0 SF per 32 (one
// UTCCP + 4 `kind::mxf8f6f4.block32` MMAs per stage), and their L1 epilogue is upstream's FP8 one (cross-warp-pair
// amax, UE8M0 per 32, FP8 E4M3 64B-swizzled TMA store). Shared weights use upstream's gate/up interleave
// (granularity 8). With `kNumSharedExperts == 0` every shared branch is compiled out (routed path = port_v0).
// BF16 combine.
#pragma once

#include <cstdint>
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/math.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

namespace nvfp4_mega {

// Optional per-CTA phase trace (kTrace): 16 u64 slots per CTA, see the host `get_nvfp4_mega_moe_trace`
enum TraceSlot : uint32_t {
    kEntry = 0, kDispatchDone = 1, kMmaFirst = 2, kMmaLast = 3, kMmaWaitFull = 4, kMmaWaitTmemEmpty = 5,
    kNumL1Tasks = 6, kNumL2Tasks = 7, kMmaL1Span = 8, kMmaL2Span = 9, kEpilogueDone = 10, kAfterGridSync = 11,
    kCombineDone = 12, kLoadWaitTokens = 13, kLoadWaitL2Dep = 14, kEpiWaitTmemFull = 15, kNumTraceSlots = 16
};
CUTLASS_DEVICE unsigned long long global_timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}


// sgl-deep-gemm 0.2.6 common/math.cuh: E4M3 reciprocal table built with `__frcp_rn`, so a lookup is
// bit-identical to computing the reciprocal
constexpr uint32_t kNumSFInvLutEntries = 256;

CUTLASS_DEVICE void init_sf_inv_lut(float* lut, const uint32_t& lane_idx) {
    #pragma unroll
    for (uint32_t b = lane_idx; b < kNumSFInvLutEntries; b += 32) {
        __nv_fp8_e4m3 q;
        q.__x = static_cast<__nv_fp8_storage_t>(b);
        const float sf = static_cast<float>(q);
        lut[b] = sf > 0.0f ? __frcp_rn(sf) : 0.0f;
    }
}

// Per-16 SF of two rows: E4M3(amax / 6) and its reciprocal
CUTLASS_DEVICE void get_sf_inv_from_lut(const float2& amax, const float* lut, float2& sf_inv, uint2& sf_bits) {
    constexpr float kInvMax = 1.0f / 6.0f;
    const __nv_fp8_e4m3 qx(amax.x * kInvMax), qy(amax.y * kInvMax);
    sf_bits = {qx.__x, qy.__x};
    sf_inv = {lut[qx.__x], lut[qy.__x]};
}

// Two E2M1 bytes: byte 0 = {lo: lower.x, hi: upper.x}, byte 1 = {lo: lower.y, hi: upper.y}
CUTLASS_DEVICE uint32_t cast_into_e2m1x2_pairs(const float2& lower, const float2& upper) {
    uint32_t packed;
    asm volatile(
        "{\n\t"
        ".reg .b8 byte0;\n\t"
        ".reg .b8 byte1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %3, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %2;\n\t"
        "mov.b32 %0, {byte0, byte1, byte0, byte1};\n\t"
        "}\n"
        : "=r"(packed)
        : "f"(lower.x), "f"(lower.y), "f"(upper.x), "f"(upper.y));
    return packed;
}

// `tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16` (sgl-deep-gemm 0.2.6 ptx/tcgen05.cuh)
struct SM100_MMA_MXF4NVF4_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc,
        uint32_t const& tmem_sfa,
        uint32_t const& tmem_sfb) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#else
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#endif
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
               "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

} // namespace nvfp4_mega

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull, uint32_t kNumPullTokens,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath, bool kWithRMSNorm,
    bool kTrace,
    typename output_dtype_t,
    bool kHasShared = (kNumSharedExperts > 0),
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumPullTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::inference::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = mega_moe::inference::TaskInfo<kHasShared>
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_nvfp4_mega_moe_inference_impl(
    void* y,
    int* cumulative_local_expert_recv_stats,
    const float* __restrict__ l1_alphas,
    const float* __restrict__ l2_alphas,
    const float* __restrict__ l2_act_scales,
    unsigned long long* trace,
    const uint32_t num_tokens,
    const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
    const __grid_constant__ layout::inference::MegaMoEPartialActMaps partial_act_maps,
    const uint8_t* sm_locality_domains,
    const output_dtype_t* rms_weights,
    const float rms_eps
) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    constexpr bool kIsOutputFP32 = cute::is_same_v<output_dtype_t, float>;
    DG_STATIC_ASSERT(kIsOutputFP32 or cute::is_same_v<output_dtype_t, nv_bfloat16>, "Invalid output dtype");

    // Use one domain when clusters cannot split evenly across device locality domains
    constexpr uint32_t kNumLocalityDomains =
        L1_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 and
        L2_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 ? kNumDeviceLocalityDomains : 1;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    unsigned long long* const cta_trace = kTrace ? trace + sm_idx * nvfp4_mega::kNumTraceSlots : nullptr;
    if constexpr (kTrace) {
        if (thread_idx == 0)
            cta_trace[nvfp4_mega::kEntry] = nvfp4_mega::global_timer();
    }

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
    }

    // Workspaces and Buffer
    const auto buffer = layout::inference::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        /*with_sf=*/ true,
        kNumSharedExperts,
        /*nvfp4=*/ true
    );
    const auto workspace = buffer.workspace;

    using L2KBlockDependency = mega_moe::inference::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;
    constexpr uint32_t kMaskWords = L2KBlockDependency::kNumWords;  // m4 port
    DG_STATIC_ASSERT(kNumRingBlocks <= layout::inference::MegaMoESignals::kNumMaxRingBlocks / kMaskWords,
                     "m4 port: ring readiness masks exceed the reserved workspace");

    // SF and its buffer configs
    // NOTES: NVFP4 has one E4M3 SF per 16 elements; one uint32 holds the 4 SFs of a 64-element chunk
    constexpr uint32_t kGranK = 16;
    constexpr uint32_t kSFChunkK = kGranK * 4;
    constexpr uint32_t kNumSFChunksPerBlock = BLOCK_K / kSFChunkK;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(BLOCK_K % kSFChunkK == 0, "Invalid block K");
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // Map a token index within a block to the UTCCP 4x32 SF layout
    const auto transform_sf_token_idx_in_block = [](const uint32_t& token_idx_in_block) {
        return (token_idx_in_block & ~127u) + (token_idx_in_block & 31u) * 4 + ((token_idx_in_block >> 5) & 3u);
    };

    // Data types
    // NOTES: A (tokens) and B (weights) are packed E2M1 (2 per byte) in byte-addressed smem; only the MMA
    // instruction descriptor sees the real formats. Dense `float_e2m1_t` resolves to `MXF4Format::E2M1`.
    using a_dtype_t = uint8_t;
    using b_dtype_t = uint8_t;
    using mma_ab_fmt_t = cutlass::float_e2m1_t;
    using sf_fmt_t = cutlass::float_ue4m3_t;

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    // NOTES: `BLOCK_K` (scheduler, K blocks) is in elements; smem / TMA K offsets are in bytes
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t BLOCK_K_BYTES = BLOCK_K / 2;
    constexpr uint32_t UMMA_BLOCK_K_BYTES = 128;
    constexpr uint32_t UMMA_K = 64;                         // Elements per `kind::mxf4nvf4` MMA
    constexpr uint32_t UMMA_K_BYTES = UMMA_K / 2;
    constexpr uint32_t kNumMMAsPerSFChunk = kSFChunkK / UMMA_K;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K_BYTES == UMMA_BLOCK_K_BYTES, "One 128-byte swizzle atom per K block");
    DG_STATIC_ASSERT(kNumMMAsPerSFChunk == 1, "One block16 MMA per SF chunk");

    // Fused MXFP8 shared expert (upstream's FP8 path): a 128-byte stage holds 128 FP8 elements, one UE8M0 SF per
    // 32 elements, one uint32 (4 SFs) per row and stage, four `kind::mxf8f6f4` MMAs of 32 elements per stage
    using shared_ab_fmt_t = cutlass::float_e4m3_t;
    using shared_sf_fmt_t = cutlass::float_ue8m0_t;
    constexpr uint32_t SHARED_BLOCK_K = BLOCK_K_BYTES;
    constexpr uint32_t kSharedGranK = 32;
    constexpr uint32_t kNumSharedSFChunksPerBlock = SHARED_BLOCK_K / (kSharedGranK * 4);
    constexpr uint32_t SHARED_UMMA_K = 32;
    DG_STATIC_ASSERT(kNumSharedSFChunksPerBlock == 1, "One UE8M0 SF word per row and shared stage");
    DG_STATIC_ASSERT(L1_SHAPE_K % SHARED_BLOCK_K == 0 and SHARED_L2_SHAPE_K % SHARED_BLOCK_K == 0, "Invalid shared shape");
    // K blocks of a task: routed tasks step 256 NVFP4 elements, shared tasks 128 FP8 elements (both 128 bytes)
    const auto get_num_k_blocks = [](const task_info_t& task_info) {
        return task_info.is_shared() ? task_info.shape_k / SHARED_BLOCK_K : task_info.shape_k / BLOCK_K;
    };

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;
    // Prefetch so the TMEM stage is released earlier, keeping the epilogue off the critical path
    constexpr uint32_t ATOM_M = 8;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // NOTES: NVFP4 CD output for L1 (2 TMA stages, BLOCK_N/2 post-SwiGLU = 32 bytes per row), BF16 output for L2
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t L1_OUT_BLOCK_N_BYTES = L1_OUT_BLOCK_N / 2;

    constexpr bool kPullSfWithTma = kNumRanks == 8 && kNumPullTokens == 1 && kNumBytesPerPull == kHidden / 2;
    constexpr uint32_t kPullSfWords = kHidden / kSFChunkK;
    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kNumExperts];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kNumDispatchWarps][kNumPullTokens][kNumBytesPerPull];
        union {
            alignas(kSharedMemoryAlignment) uint8_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
            // Shared expert L1 output (FP8 + packed UE8M0), upstream's layout; one element when there is none
            struct {
                alignas(kSharedMemoryAlignment) cutlass::float_e4m3_t data[kNumEpilogueWarpgroups][kNumTMAStoreStages][kHasShared ? STORE_BLOCK_M * L1_OUT_BLOCK_N : 1];
                uint16_t packed_sf[kNumEpilogueWarpgroups][kHasShared ? STORE_BLOCK_M : 1];
            } shared_l1;
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K_BYTES];
        alignas(kSharedMemoryAlignment) b_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K_BYTES];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * kNumSFChunksPerBlock];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * kNumSFChunksPerBlock];
        union {
            float sum_sq[2][kNumEpilogueWarps];
            // Shared expert L1 epilogue: warp-pair amax for the per-32 UE8M0 SF (as small as `sum_sq` when unused)
            float2 amax[kNumEpilogueWarps][kHasShared ? STORE_BLOCK_M / 2 : 1];
        } reduction;
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
        float sf_inv_lut[nvfp4_mega::kNumSFInvLutEntries];
        alignas(16) uint32_t dispatch_sf[kPullSfWithTma ? kNumDispatchWarps : 1][kPullSfWithTma ? kPullSfWords : 1];
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, reduction);
    // NOTES: the host launches with the whole SM shared memory
    DG_STATIC_ASSERT(sizeof(SharedStorage) <= 232448, "Shared memory overflow");
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Send buffers
    constexpr auto pull_layout = layout::inference::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::inference::Buffer(
        pull_layout, kNumDispatchWarps, kNumPullTokens,
        static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            // The bytes must be 8 bytes aligned
            ptx::st_shared_bulk(
                shared_storage.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    } else if (warp_idx == 4) {
        nvfp4_mega::init_sf_inv_lut(shared_storage.sf_inv_lut, lane_idx);
    }
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Task scheduler
    auto scheduler = mega_moe::inference::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks, kNumLocalityDomains,
        kNumSharedExperts>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos
    );

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
    constexpr uint32_t kRMSNormBarrierStartIdx = kEpilogueWGBarrierStartIdx + kNumEpilogueWarpgroups;
    DG_STATIC_ASSERT(kRMSNormBarrierStartIdx + kNumEpilogueWarps / 2 <= 16, "Too many RMSNorm barriers");

    // NVLink barrier tags
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 1;

    // Adjust registers
    // NOTES: more experts per rank will cost more schedulers' registers
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64;
    constexpr uint32_t kNumDispatchRegisters = kUseMoreEpilogueRegisters ? 48 : 96;
    constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 88;
    constexpr uint32_t kNumEpilogueRegisters = kUseMoreEpilogueRegisters ? 208 : 160;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumPullTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumPullTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumPullTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        // Count experts' tokens
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
           atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Get SM offsets; the last SM publishes the expert's total count to its owner rank
        #pragma unroll
        for (uint32_t expert_idx = thread_idx; expert_idx < kNumExperts; expert_idx += kNumDispatchThreads) {
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(shared_storage.expert_token_count[expert_idx]);
            const auto old_status = ptx::atomic_add(workspace.get_expert_send_count_ptr(expert_idx), send_value);
            shared_storage.expert_token_count[expert_idx] = static_cast<uint32_t>(old_status);
            if (static_cast<uint32_t>(old_status >> 32) == kNumSMs - 1) {
                const auto dst_rank_idx = expert_idx / kNumExpertsPerRank, dst_local_expert_idx = expert_idx % kNumExpertsPerRank;
                const auto expert_status = (1ull << 32) | static_cast<uint32_t>(old_status + send_value);
                ptx::st_relaxed_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx),
                    expert_status);
                ptx::red_add_relaxed_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Write source indices (~2 us with 512 tokens)
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const auto dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, dst_rank_idx), token_topk_idx + 1);
        });

        // Wait for every source rank's token count
        scheduler.fetch_expert_recv_count();

        // Ensure all dispatch warps have read the counts before cleanup
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from the remote ranks into the local ring buffer
        uint32_t pull_mbarrier_phase = 0, num_pull_tokens = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];
        const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;
        uint32_t expert_block_m = 0;

        // A batch pulls one whole token per lane, unless a token is wider than one pull: then a batch is one token
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        constexpr uint32_t kNumTokenBytes = kHidden / 2;  // Packed E2M1
        constexpr uint32_t kNumChunks = kNumTokenBytes / kNumBytesPerPull;
        constexpr uint32_t kNumSFUint32 = kHidden / kSFChunkK;
        constexpr uint32_t kNumSFIters = math::constexpr_ceil_div(kNumPullTokens * kNumSFUint32, 32u);
        constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
        DG_STATIC_ASSERT(0 < kNumPullTokens and kNumPullTokens <= 32, "Invalid pull tokens");
        DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kNumTokenBytes, "kNumBytesPerPull must divide the token bytes");
        DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % kSFChunkK == 0, "Invalid SF");
        DG_STATIC_ASSERT(kNumChunks == 1 or kNumPullTokens == 1, "A multi-token batch requires one chunk");

        // One batched lane owns one token: remote rank, saved source index, pool token and M-block tail flag
        uint32_t stored_rank_idx = 0, stored_pool_token_idx = 0;
        uint32_t stored_src_token_topk_idx = 0;
        bool stored_is_last_token_in_block = false;

        // Single-token values are uniform; wider batches broadcast from their owner lanes.
        const auto get_stored_value = [&](const auto& value, const uint32_t pull_token_idx) {
            return kNumPullTokens == 1 ? value : ptx::exchange(value, pull_token_idx);
        };
        const auto wait_ring_slot = [&](const uint32_t pool_token_idx) {
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;
            const uint32_t target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(pool_block_idx % kNumRingBlocks);
                while (ptx::ld_acq(empty_ptr) < target);
            }
        };
        const auto batched_pull = [&]() {
            const uint32_t num_current_pull_tokens = kNumPullTokens == 1 ? 1u : num_pull_tokens;
            const uint32_t src_token_topk_idx = stored_src_token_topk_idx;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;
            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), stored_rank_idx);

            // Match the original single-token ring wait before issuing its chunks.
            if constexpr (kNumPullTokens == 1)
                wait_ring_slot(stored_pool_token_idx);
            const auto issue_pull = [&](const uint32_t chunk_idx, const uint32_t pull_token_idx, void* src_ptr) {
                ptx::tma_load_1d(
                    pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(),
                    math::advance_ptr(src_ptr, chunk_idx * kNumBytesPerPull), pull_mbarrier, kNumBytesPerPull);
            };
            const auto issue_pull_store = [&](const uint32_t chunk_idx, const uint32_t pull_token_idx) {
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                uint32_t chunk_phase = pull_mbarrier_phase ^ (chunk_idx & 1u);
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, chunk_phase);
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, chunk_idx * kNumBytesPerPull),
                    pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(), kNumBytesPerPull);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };

            if constexpr (kNumPullTokens == 1) {
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t chunk_idx = 0; chunk_idx < kNumChunks; ++ chunk_idx) {
                        issue_pull(chunk_idx, 0, src_base_ptr);
                        if constexpr (kPullSfWithTma) {
                            auto sf_ptr = sym_buffer.map(buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(), stored_rank_idx);
                            ptx::tma_load_1d(shared_storage.dispatch_sf[warp_idx], sf_ptr, pull_mbarrier, kPullSfWords * sizeof(uint32_t));
                        }
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull + (kPullSfWithTma ? kPullSfWords * sizeof(uint32_t) : 0));
                        if (chunk_idx + 1 < kNumChunks)
                            issue_pull_store(chunk_idx, 0);
                    }
                }
            } else {
                // Broadcast one address, then issue TMA from the elected thread.
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto src_ptr = ptx::exchange(src_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        if (pull_token_idx < num_current_pull_tokens)
                            issue_pull(0, pull_token_idx, src_ptr);
                    }
                    __syncwarp();
                }
                if (cute::elect_one_sync())
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, num_current_pull_tokens * kNumBytesPerPull);
            }
            __syncwarp();

            if constexpr (kNumPullTokens > 1) {
                if (lane_idx < num_current_pull_tokens)
                    wait_ring_slot(stored_pool_token_idx);
                __syncwarp();
            }

            // Read weights early and consume them after the independent data/SF work.
            const float weight = (kNumPullTokens == 1 or lane_idx < num_current_pull_tokens) ? *sym_buffer.map(
                buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, stored_rank_idx) : 0.0f;
            // Per-token FP32 factor of the NVFP4 token (amax / (6 * 448)), applied in the L1 epilogue
            const float x_scale = (kNumPullTokens == 1 or lane_idx < num_current_pull_tokens) ? *sym_buffer.map(
                buffer.input_x_scales_buffer.get_base_ptr<float>() + src_token_idx, stored_rank_idx) : 0.0f;

            if constexpr (kPullSfWithTma) {
                uint32_t scale_phase = pull_mbarrier_phase;
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, scale_phase);
            }
            // Copy packed SFs cooperatively; a single token already has a column index.
            #pragma unroll
            for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                const uint32_t sf_idx = sf_batch_idx * 32 + lane_idx;
                const uint32_t pull_token_idx = sf_idx / kNumSFUint32;
                const uint32_t sf_col_idx = kNumPullTokens == 1 ? sf_idx : sf_idx % kNumSFUint32;
                const uint32_t rank_idx = get_stored_value(stored_rank_idx, pull_token_idx);
                const uint32_t token_idx = get_stored_value(src_token_idx, pull_token_idx);
                const uint32_t pool_token_idx = get_stored_value(stored_pool_token_idx, pull_token_idx);
                if (sf_idx < num_current_pull_tokens * kNumSFUint32) {
                    const auto remote_sf_ptr = sym_buffer.map(
                        buffer.input_sf_buffer.get_data_buffer(token_idx).get_base_ptr<uint32_t>(), rank_idx);
                    const uint32_t ring_block_idx = (pool_token_idx / BLOCK_M) % kNumRingBlocks;
                    const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(pool_token_idx % BLOCK_M);
                    local_sf_ptr[static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + sf_ring_token_idx] =
                        kPullSfWithTma ? shared_storage.dispatch_sf[warp_idx][sf_col_idx] : remote_sf_ptr[sf_col_idx];
                }
            }
            __syncwarp();

            // Keep single-token metadata and its last store in the same elected block.
            if constexpr (kNumPullTokens == 1) {
                if (cute::elect_one_sync()) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *buffer.l1_x_scales_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = x_scale;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                    issue_pull_store(kNumChunks - 1, 0);
                }
            } else {
                if (lane_idx < num_current_pull_tokens) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *buffer.l1_x_scales_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = x_scale;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                }
                __syncwarp();
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto dst_ptr = ptx::exchange(dst_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        uint32_t batch_phase = pull_mbarrier_phase;
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, batch_phase);
                        if (pull_token_idx < num_current_pull_tokens) {
                            ptx::tma_store_1d(dst_ptr,
                                pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(), kNumBytesPerPull);
                        }
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
            // Drain every elected issuer before publishing readiness.
            ptx::tma_store_wait<0>();
            __syncwarp();
            if (kNumPullTokens == 1 ? cute::elect_one_sync() : lane_idx < num_current_pull_tokens) {
                // The last valid token also accounts for the block's padding
                ptx::red_add_rel(workspace.get_l1_full_count_ptr((stored_pool_token_idx / BLOCK_M) % kNumRingBlocks),
                    stored_is_last_token_in_block ? BLOCK_M - (stored_pool_token_idx % BLOCK_M) : 1u);
            }
            __syncwarp();
            pull_mbarrier_phase ^= kNumChunks & 1u;
            num_pull_tokens = 0;
        };

        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++ current_expert_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }

            // Finish all tokens
            if (current_expert_idx >= kNumExpertsPerRank) {
                if (num_pull_tokens > 0)
                    batched_pull();
                break;
            }

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                expert_block_m = scheduler.get_expert_block_m(current_expert_idx);
                // A rank's slot may land after its contribution to the sum; wait for its arrival word
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    uint64_t value = 0;
                    while (j < kNumRanks and ((value = ptx::ld_volatile(workspace.get_expert_recv_count_ptr(j, current_expert_idx))) >> 32) != 1);
                    stored_rank_count[i] = static_cast<uint32_t>(value);
                }
                __syncwarp();
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                // Compute active count and min across all ranks
                // NOTES: reduce within each lane first, then warp-reduce once
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                // Hit in the current round
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                // Move into the next round
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Keep one token descriptor per lane; flush the batch once every stage slot is claimed
            if (kNumPullTokens == 1 or lane_idx == num_pull_tokens) {
                stored_rank_idx = current_rank_in_expert_idx;
                // Source slots are published independently of the counts.
                uint32_t source;
                while ((source = ptx::ld_volatile(workspace.get_src_token_topk_idx_ptr(
                    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank))) == 0);
                stored_src_token_topk_idx = source - 1;
                const uint32_t expert_m_block_idx = token_idx_in_expert / expert_block_m;
                const uint32_t token_idx_in_block = token_idx_in_expert % expert_block_m;
                stored_pool_token_idx = (expert_pool_block_offset + expert_m_block_idx) * BLOCK_M + token_idx_in_block;
                // The expert may end before the block is full
                stored_is_last_token_in_block = token_idx_in_block + 1 == expert_block_m or
                                                token_idx + 1 == expert_end_idx;
            }
            if constexpr (kNumPullTokens == 1) {
                batched_pull();
            } else {
                __syncwarp();
                if (++ num_pull_tokens == kNumPullTokens)
                    batched_pull();
            }
        }

        if constexpr (kTrace) {
            if (lane_idx == 0)
                atomicMax(cta_trace + nvfp4_mega::kDispatchDone, nvfp4_mega::global_timer());
        }

        // Clean workspace for the next usage, and also do cumulative stats
        // NOTES: it is overlapped with combine reduction epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumDeviceLocalityDomains; ++ i) {
                    workspace.get_l1_task_count_ptr()[i] = workspace.get_l2_task_count_ptr()[i] = 0;
                    workspace.get_shared_l1_task_count_ptr()[i] = workspace.get_shared_l2_task_count_ptr()[i] = 0;
                }
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                // Expert token count (cached at fetch time) before clearing
                const auto num_recv_tokens = scheduler.get_num_tokens(i);
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }


                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    #pragma unroll
                    for (uint32_t w = 0; w < kMaskWords; ++ w)
                        *workspace.get_l2_full_mask_ptr(((expert_pool_block_offset + j) % kNumRingBlocks) * kMaskWords + w) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
            // Clear used source slots and counts across dispatch warps
            for (uint32_t pair_idx = (sm_idx - 1) * kNumDispatchWarps + warp_idx;
                 pair_idx < kNumExperts; pair_idx += (kNumSMs - 1) * kNumDispatchWarps) {
                const auto count_ptr = workspace.get_expert_recv_count_ptr(pair_idx % kNumRanks, pair_idx / kNumRanks);
                // Empty experts skip the pull-side arrival wait
                uint64_t count;
                while (((count = ptx::ld_volatile(count_ptr)) >> 32) != 1);
                const uint32_t num_source_tokens = static_cast<uint32_t>(count);
                for (uint32_t source_idx = lane_idx; source_idx < num_source_tokens; source_idx += 32)
                    *workspace.get_src_token_topk_idx_ptr(pair_idx / kNumRanks, pair_idx % kNumRanks, source_idx) = 0;
                __syncwarp();
                *count_ptr = 0;
            }
        }

        // Wait for all ranks to finish cleaning
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* Before the NVLink barrier, there is a grid sync */ true,
            /* At the end of kernel does not need to sync */ false
        );
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto num_tma_rows = task_info.get_umma_aligned_valid_m() / 2;
            auto tensor_map_a_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                  /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            if (num_tma_rows < LOAD_BLOCK_M)
                tensor_map_a_ptr = &partial_act_maps.maps[static_cast<uint32_t>(task_info.block_phase) - 1]
                    [num_tma_rows / layout::inference::MegaMoEPartialActMaps::kRowStep - 1];
            const auto tensor_map_sfa_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = get_num_k_blocks(task_info);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                const auto t_wait = kTrace ? nvfp4_mega::global_timer() : 0ull;
                while (ptx::ld_acq(ptr) != num_expected_tokens);
                if constexpr (kTrace) {
                    if (lane_idx == 0)
                        cta_trace[nvfp4_mega::kLoadWaitTokens] += nvfp4_mega::global_timer() - t_wait;
                }
                ptx::fence_async_global();
            } else if (task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
                ptx::fence_async_global();
            }

            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx * kMaskWords), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear2) {
                    const auto t_wait = kTrace ? nvfp4_mega::global_timer() : 0ull;
                    l2_k_block_dependency.wait(k_block_idx);
                    if constexpr (kTrace) {
                        if (lane_idx == 0)
                            cta_trace[nvfp4_mega::kLoadWaitL2Dep] += nvfp4_mega::global_timer() - t_wait;
                    }
                }

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index (K in bytes for the packed tokens)
                uint32_t m_idx = block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K_BYTES;
                const uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * kNumSFChunksPerBlock;

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += num_tma_rows;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx], k_idx, m_idx, 2);
                    // NOTES: the SF box is `SF_BLOCK_M x kNumSFChunksPerBlock` (host descriptor), one TMA
                    // Shared tasks: one SF word per row and stage (the shared SF descriptors' box is `SF_BLOCK_M x 1`)
                    const bool is_shared_task = kHasShared and task_info.is_shared();
                    if (is_shared_task)
                        sfa_k_idx = k_block_idx * kNumSharedSFChunksPerBlock;
                    tma::copy<SF_BLOCK_M, kNumSFChunksPerBlock, 0>(
                        tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    if (is_leader_cta) {
                        const uint32_t num_sfa_bytes = is_shared_task ?
                            SF_BLOCK_M * kNumSharedSFChunksPerBlock * static_cast<uint32_t>(sizeof(uint32_t)) :
                            static_cast<uint32_t>(sizeof(SharedStorage::smem_sfa[0]));
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            2 * (num_tma_rows * BLOCK_K_BYTES * sizeof(a_dtype_t) + num_sfa_bytes));
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto tensor_map_b_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                          task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_weights :
                                          task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights :
                                        /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
            const auto tensor_map_sfb_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf :
                                          /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

            const auto shape_k = task_info.shape_k;
            const auto shape_n = task_info.shape_n;
            const auto shape_sfb_k = math::ceil_div(shape_k, kSFChunkK);
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = get_num_k_blocks(task_info);
            const bool is_shared_task = kHasShared and task_info.is_shared();

            const uint32_t half_n = shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
            const uint32_t half_n_idx = n_idx - half_idx * half_n, expert_idx = is_shared_task ? 0 : task_info.local_expert_idx;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset (K in bytes: the weights' tensor map is byte-typed)
                uint32_t k_idx = k_block_idx * BLOCK_K_BYTES;
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = is_shared_task ? k_block_idx * kNumSharedSFChunksPerBlock :
                    task_info.local_expert_idx * shape_sfb_k + k_block_idx * kNumSFChunksPerBlock;

                // TMA copy weights with SF
                if (cute::elect_one_sync()) {
                    tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4>(
                        tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                    tma::copy<BLOCK_N, kNumSFChunksPerBlock, 0>(
                        tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                    if (is_leader_cta) {
                        const uint32_t num_sfb_bytes = is_shared_task ?
                            SF_BLOCK_N * kNumSharedSFChunksPerBlock * static_cast<uint32_t>(sizeof(uint32_t)) :
                            static_cast<uint32_t>(sizeof(SharedStorage::smem_sfb[0]));
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            sizeof(SharedStorage::smem_b[0]) * 2 + num_sfb_bytes * 2);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            // Make instruction descriptor with block scaling
            // NOTES: always swap A/B
            auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                    mma_ab_fmt_t, mma_ab_fmt_t, float, sf_fmt_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            // Shared expert: upstream's MXFP8 x MXFP8 descriptor (E4M3 A/B, UE8M0 per 32)
            auto shared_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                    shared_ab_fmt_t, shared_ab_fmt_t, float, shared_sf_fmt_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, UMMA_BLOCK_K_BYTES, kSwizzleAMode>(shared_storage.smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, UMMA_BLOCK_K_BYTES, kSwizzleBMode>(shared_storage.smem_b[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo;
            const uint32_t b_desc_lo = b_desc.lo;

            // Checks for MMA instructions
            DG_STATIC_ASSERT((UMMA_M == 64  and UMMA_N %  8 == 0 and  8 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            task_info_t task_info;
            unsigned long long tr_wait_full = 0, tr_wait_tmem = 0, tr_span[2] = {0, 0}, tr_count[2] = {0, 0};
            while (scheduler.get_next_task(task_info)) {
                const auto num_k_blocks = get_num_k_blocks(task_info);
                const bool is_shared_task = kHasShared and task_info.is_shared();
                const auto t_task = kTrace ? nvfp4_mega::global_timer() : 0ull;
                const uint32_t tr_phase = (task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 or
                                           task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1) ? 0 : 1;
                if constexpr (kTrace) {
                    if (current_iter_idx == 0 and lane_idx == 0)
                        cta_trace[nvfp4_mega::kMmaFirst] = t_task;
                }

                // Dynamic update of UMMA N based on effective M
                if (is_shared_task)
                    mma::sm100::update_instr_desc_with_umma_n(shared_instr_desc, task_info.get_umma_aligned_valid_m());
                else
                    mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();
                const auto t_tmem = kTrace ? nvfp4_mega::global_timer() : 0ull;
                if constexpr (kTrace)
                    tr_wait_tmem += t_tmem - t_task;

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                // Launch MMAs
                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait TMA load completion
                    const auto t_full = kTrace ? nvfp4_mega::global_timer() : 0ull;
                    shared_storage.full_barriers[stage_idx].wait(phase);
                    ptx::tcgen05_after_thread_sync();
                    if constexpr (kTrace)
                        tr_wait_full += nvfp4_mega::global_timer() - t_full;

                    const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                    const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                    if (is_shared_task) {
                        // Shared expert (upstream's FP8 path): one UTCCP of the stage's SF words, then 4 MMAs of
                        // 32 FP8 elements, each selecting its UE8M0 byte with the SF id
                        if (cute::elect_one_sync()) {
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfa[stage_idx] + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfb[stage_idx] + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t k = 0; k < SHARED_BLOCK_K / SHARED_UMMA_K; ++ k) {
                                const auto runtime_instr_desc =
                                    mma::sm100::make_runtime_instr_desc_with_sf_id(shared_instr_desc, k, k);
                                a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, 0, k * SHARED_UMMA_K);
                                b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(b_desc_base_lo, 0, k * SHARED_UMMA_K);
                                ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                    b_desc, a_desc, accum_stage_idx * UMMA_N,
                                    k_block_idx > 0 or k > 0, runtime_instr_desc,
                                    kTmemStartColOfSFB, kTmemStartColOfSFA);
                            }
                        }
                    } else if (cute::elect_one_sync()) {
                        // Per 64-K SF chunk: UTCCP its SFA/SFB words into the same TMEM columns, then one block16 MMA
                        // NOTES: tcgen05 ops from one thread execute in order, so the next chunk's UTCCP cannot overtake
                        //        the previous MMA's SF reads (sgl-deep-gemm 0.2.6 NVFP4 path)
                        #pragma unroll
                        for (uint32_t sf_chunk_idx = 0; sf_chunk_idx < kNumSFChunksPerBlock; ++ sf_chunk_idx) {
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfa[stage_idx] + sf_chunk_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfb[stage_idx] + sf_chunk_idx * SF_BLOCK_N + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }

                            // Issue UMMA: K-major, a single 128-byte atom, so the K offset is in bytes within the atom
                            const uint32_t in_atom_byte_idx = sf_chunk_idx * UMMA_K_BYTES;
                            const auto runtime_instr_desc = mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, 0, 0);
                            a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, 0, in_atom_byte_idx);
                            b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(b_desc_base_lo, 0, in_atom_byte_idx);
                            nvfp4_mega::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                                b_desc, a_desc, accum_stage_idx * UMMA_N,
                                k_block_idx > 0 or sf_chunk_idx > 0, runtime_instr_desc,
                                kTmemStartColOfSFB, kTmemStartColOfSFA);
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
                if constexpr (kTrace) {
                    tr_span[tr_phase] += nvfp4_mega::global_timer() - t_tmem;
                    tr_count[tr_phase] += 1;
                }
            }
            if constexpr (kTrace) {
                if (lane_idx == 0) {
                    cta_trace[nvfp4_mega::kMmaLast] = nvfp4_mega::global_timer();
                    cta_trace[nvfp4_mega::kMmaWaitFull] = tr_wait_full;
                    cta_trace[nvfp4_mega::kMmaWaitTmemEmpty] = tr_wait_tmem;
                    cta_trace[nvfp4_mega::kNumL1Tasks] = tr_count[0];
                    cta_trace[nvfp4_mega::kNumL2Tasks] = tr_count[1];
                    cta_trace[nvfp4_mega::kMmaL1Span] = tr_span[0];
                    cta_trace[nvfp4_mega::kMmaL2Span] = tr_span[1];
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // Do mainloop by the leader CTA
        if (is_leader_cta)
            scheduler.mainloop(num_tokens, sm_locality_domains);
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - Store blocks are further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Subtract one per peer; its completion notification adds one back
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::red_add_rel_sys(workspace.get_combine_ready_count_ptr(epilogue_thread_idx), uint64_t(-1));

        // Wait for dispatch warps to cache expert counts before starting the epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            const auto t_epi = kTrace ? nvfp4_mega::global_timer() : 0ull;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();
            if constexpr (kTrace) {
                if (epilogue_warp_idx == 0 and lane_idx == 0)
                    cta_trace[nvfp4_mega::kEpiWaitTmemFull] += nvfp4_mega::global_timer() - t_epi;
            }

            // MMA completion ensures all consumer warps have read the task before its slot is reused.
            scheduler.release_task_info();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            const uint32_t m_idx = block_idx * BLOCK_M;
            const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;  // Full-pool offset for non-ring metadata
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            uint32_t n_idx = n_block_idx * BLOCK_N;

            if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 or task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1) {
                if (not task_info.is_shared()) {
                    // Wait L2 block empty
                    const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                    const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * (pool_block_idx / kNumRingBlocks);
                    while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks);
                }

                if (kHasShared and task_info.is_shared()) {
                    // Shared expert L1 epilogue: upstream's FP8 one verbatim (gate/up interleaved with granularity 8,
                    // weight 1, cross-warp-pair amax, UE8M0 per 32, FP8 E4M3 TMA store, packed SFs to `shared_l2_sf_buffer`)
                    #pragma unroll
                    for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                        // Early break if the entire store block is beyond the valid token range
                        if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                            break;
                        }

                        // Iterate all atoms in the store block
                        uint4 raw_values[2][2];
                        float2 activation_values[kNumAtomsPerStore][2];
                        float2 amax_values[kNumAtomsPerStore];
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            const uint32_t j = s * kNumAtomsPerStore + i;

                            // Shared expert tokens take weight 1
                            const float2 weights = {1.0f, 1.0f};

                            // Load two atoms, then consume them in order
                            if (i % 2 == 0) {
                                const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                                #pragma unroll
                                for (uint32_t half_idx = 0; half_idx < 2; ++ half_idx) {
                                    auto& values = raw_values[0][half_idx];
                                    if (i + 1 < kNumAtomsPerStore) {
                                        auto& next_values = raw_values[1][half_idx];
                                        cute::SM100_TMEM_LOAD_16dp256b2x::copy(tmem_addr | (half_idx << 20),
                                            values.x, values.y, values.z, values.w,
                                            next_values.x, next_values.y, next_values.z, next_values.w);
                                    } else {
                                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | (half_idx << 20),
                                            values.x, values.y, values.z, values.w);
                                    }
                                }
                                cutlass::arch::fence_view_async_tmem_load();
                            }

                            // Signal tensor memory consumed on the last atom
                            if (j == WG_BLOCK_M / ATOM_M - 1) {
                                ptx::tcgen05_before_thread_sync();
                                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                            }

                            // Apply SwiGLU: silu(gate) * up
                            const auto fp32_values = reinterpret_cast<float2*>(raw_values[i % 2]);
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + 0]);
                                auto bf16_up =   __float22bfloat162_rn(fp32_values[k * 2 + 1]);

                                // Clamp
                                if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                    bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                    bf16_up = ptx::clamp_bf16x2_no_nan(bf16_up, {kActivationClamp, kActivationClamp});
                                }

                                // SwiGLU
                                auto gate = ptx::cvt_bf16x2_to_fp32x2(bf16_gate);
                                const auto neg_gate_exp = kFastMath ?
                                    math::fast_exp_ftz(make_float2(-gate.x, -gate.y)) :
                                    make_float2(expf(-gate.x), expf(-gate.y));
                                const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                                if constexpr (kFastMath) {
                                    gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                                } else {
                                    gate = {gate.x / denom.x, gate.y / denom.y};
                                }
                                const auto up = ptx::cvt_bf16x2_to_fp32x2(bf16_up);
                                activation_values[i][k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                            }

                            // Amax reduction (thread-level)
                            float2 thread_local_amax = {0.f, 0.f};
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                                thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                            }

                            // Amax reduction (warp-level)
                            amax_values[i].x = math::warp_reduce<4, true>(
                                thread_local_amax.x, math::ReduceMax<float>());
                            amax_values[i].y = math::warp_reduce<4, true>(
                                thread_local_amax.y, math::ReduceMax<float>());

                            // Reduce amax (warp-pair-level)
                            if (lane_idx < 4)
                                shared_storage.reduction.amax[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                            __syncwarp();
                        }

                        // Wait shared memory release from previous TMA store
                        // And fence `shared_storage.reduction.amax`
                        const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                        ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Cast to FP8 E4M3 and store into shared memory
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            // Reduce amax (warp-pair-level)
                            const float2 wp_amax =
                                shared_storage.reduction.amax[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                            amax_values[i].x = fmaxf(amax_values[i].x, wp_amax.x);
                            amax_values[i].y = fmaxf(amax_values[i].y, wp_amax.y);

                            // Calculate SF
                            const uint2 sf_exp = {math::get_ue8m0_sf_exp(amax_values[i].x),
                                                  math::get_ue8m0_sf_exp(amax_values[i].y)};
                            const float2 sf_inv = {math::get_ue8m0_sf_inv<float>(sf_exp.x),
                                                   math::get_ue8m0_sf_inv<float>(sf_exp.y)};

                            // Cast
                            const float2 upper = __fmul2_rn(activation_values[i][0], sf_inv);
                            const float2 lower = __fmul2_rn(activation_values[i][1], sf_inv);
                            const auto fp8x4_values = __nv_fp8x4_e4m3(make_float4(upper.x, upper.y, lower.x, lower.y));

                            // STSM
                            uint32_t row = lane_idx;
                            uint32_t col = warp_idx_in_wg;
                            const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.shared_l1.data[epilogue_wg_idx][tma_stage_idx])
                                + i * ATOM_M * L1_OUT_BLOCK_N
                                + row * L1_OUT_BLOCK_N
                                // Use 64B swizzle for SwiGLU, so divided by 2
                                + (col ^ (row / 2)) * kNumBankGroupBytes;
                            ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);

                            // Pack SF beside the L1 payload; the following WG barrier orders the reads.
                            if (warp_idx_in_wg % 2 == 0 and lane_idx < 4) {
                                const auto sf_ptr = reinterpret_cast<uint8_t*>(
                                    &shared_storage.smem_d.shared_l1.packed_sf[epilogue_wg_idx][i * ATOM_M + lane_idx * 2]) + warp_idx_in_wg / 2;
                                sf_ptr[0] = static_cast<uint8_t>(sf_exp.x);
                                sf_ptr[2] = static_cast<uint8_t>(sf_exp.y);
                            }
                            __syncwarp();
                        }
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        if (warp_idx_in_wg == 0) {
                            // Store the FP8 payload with TMA
                            if (cute::elect_one_sync()) {
                                uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                                cute::tma_store_fence();
                                cute::SM90_TMA_STORE_2D::copy(
                                    &tensor_map_shared_l1_output,
                                    shared_storage.smem_d.shared_l1.data[epilogue_wg_idx][tma_stage_idx],
                                    out_n_idx,
                                    m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                                cute::tma_store_arrive();
                            }
                            __syncwarp();
                        } else if (warp_idx_in_wg == 1) {
                            // Store the packed SFs
                            const auto sf_ptr = buffer.shared_l2_sf_buffer.get_base_ptr<uint16_t>();
                            const uint64_t sf_stride = kNumSharedSFTokens;
                            for (uint32_t row_idx = lane_idx; row_idx < STORE_BLOCK_M; row_idx += 32) {
                                const uint32_t token_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_idx;
                                const auto sf_token_idx = block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(token_idx);
                                sf_ptr[(n_block_idx / 2 * sf_stride + sf_token_idx) * 2 + n_block_idx % 2] =
                                    shared_storage.smem_d.shared_l1.packed_sf[epilogue_wg_idx][row_idx];
                            }
                        }
                    }
                } else {
                    // Unified L1 epilogue: SwiGLU in place on gate/up rows interleaved per 16 output channels
                    // (host `_interleave_weights_packed_fp4`: [gate even 8, up even 8, gate odd 8, up odd 8]), so with
                    // `SM100_TMEM_LOAD_16dp256b` a lane's two halves hold output channels 2r and 2r + 1 of its warp's
                    // 16-channel group, i.e. one NVFP4 SF group per warp and one packed E2M1 byte per (lane, token)
                    float stored_cached_weight = 1.0f;
                    float stored_cached_x_scale = 1.0f;

                    // Per-expert factors: w13 global scale, and the static H input scale folded into the top-k weight
                    const float l1_alpha = __ldg(l1_alphas + task_info.local_expert_idx);
                    const float l2_act_gs = __ldg(l2_act_scales + task_info.local_expert_idx);

                    #pragma unroll
                    for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                        // Early break if the entire store block is beyond the valid token range
                        if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                            break;
                        }

                        // Iterate all atoms in the store block
                        uint4 raw_values[2][2];
                        float2 activation_values[kNumAtomsPerStore][2];
                        float2 amax_values[kNumAtomsPerStore];
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            const uint32_t j = s * kNumAtomsPerStore + i;

                            // Load top-k weights and per-token x scales from global into register caches per 32 tokens
                            DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                            if ((j * ATOM_M) % 32 == 0 and
                                (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                                const uint32_t ring_token_idx = ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx;
                                stored_cached_weight = *buffer.l1_topk_weights_buffer
                                    .get_data_buffer(ring_token_idx).template get_base_ptr<float>();
                                stored_cached_x_scale = *buffer.l1_x_scales_buffer
                                    .get_data_buffer(ring_token_idx).template get_base_ptr<float>();
                            }

                            // Load from register caches
                            const uint32_t src_lane_0 = (j * ATOM_M) % 32 + (lane_idx % 4) * 2;
                            const float2 x_scales = {
                                ptx::exchange(stored_cached_x_scale, src_lane_0 + 0),
                                ptx::exchange(stored_cached_x_scale, src_lane_0 + 1)
                            };
                            const float2 acc_scales = __fmul2_rn(x_scales, {l1_alpha, l1_alpha});
                            float2 weights = {
                                ptx::exchange(stored_cached_weight, src_lane_0 + 0),
                                ptx::exchange(stored_cached_weight, src_lane_0 + 1)
                            };
                            weights = __fmul2_rn(weights, {l2_act_gs, l2_act_gs});

                            // Load two atoms, then consume them in order
                            if (i % 2 == 0) {
                                const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                                #pragma unroll
                                for (uint32_t half_idx = 0; half_idx < 2; ++ half_idx) {
                                    auto& values = raw_values[0][half_idx];
                                    if (i + 1 < kNumAtomsPerStore) {
                                        auto& next_values = raw_values[1][half_idx];
                                        cute::SM100_TMEM_LOAD_16dp256b2x::copy(tmem_addr | (half_idx << 20),
                                            values.x, values.y, values.z, values.w,
                                            next_values.x, next_values.y, next_values.z, next_values.w);
                                    } else {
                                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | (half_idx << 20),
                                            values.x, values.y, values.z, values.w);
                                    }
                                }
                                cutlass::arch::fence_view_async_tmem_load();
                            }

                            // Signal tensor memory consumed on the last atom
                            if (j == WG_BLOCK_M / ATOM_M - 1) {
                                ptx::tcgen05_before_thread_sync();
                                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                            }

                            // Dequantize (per-token x scale and per-expert w13 scale), then SwiGLU: silu(gate) * up
                            const auto fp32_values = reinterpret_cast<float2*>(raw_values[i % 2]);
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                auto bf16_gate = __float22bfloat162_rn(__fmul2_rn(fp32_values[k * 2 + 0], acc_scales));
                                auto bf16_up =   __float22bfloat162_rn(__fmul2_rn(fp32_values[k * 2 + 1], acc_scales));

                                // Clamp
                                if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                    bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                    bf16_up = ptx::clamp_bf16x2_no_nan(bf16_up, {kActivationClamp, kActivationClamp});
                                }

                                // SwiGLU
                                auto gate = ptx::cvt_bf16x2_to_fp32x2(bf16_gate);
                                const auto neg_gate_exp = kFastMath ?
                                    math::fast_exp_ftz(make_float2(-gate.x, -gate.y)) :
                                    make_float2(expf(-gate.x), expf(-gate.y));
                                const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                                if constexpr (kFastMath) {
                                    gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                                } else {
                                    gate = {gate.x / denom.x, gate.y / denom.y};
                                }
                                const auto up = ptx::cvt_bf16x2_to_fp32x2(bf16_up);
                                activation_values[i][k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                            }

                            // Amax over the warp's 16 channels: both halves in the lane, then the 8 lanes sharing `lane % 4`
                            float2 thread_local_amax = {0.f, 0.f};
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                                thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                            }
                            amax_values[i].x = math::warp_reduce<4, true>(
                                thread_local_amax.x, math::ReduceMax<float>());
                            amax_values[i].y = math::warp_reduce<4, true>(
                                thread_local_amax.y, math::ReduceMax<float>());
                        }

                        // Wait shared memory release from previous TMA store
                        const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                        ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Cast to NVFP4 and store into shared memory; SFs go straight to global
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            float2 sf_inv;
                            uint2 sf_bits;
                            nvfp4_mega::get_sf_inv_from_lut(amax_values[i], shared_storage.sf_inv_lut, sf_inv, sf_bits);

                            // Cast: half 0 = channel 2r (low nibble), half 1 = channel 2r + 1 (high nibble), tokens c, c + 1
                            const float2 first = __fmul2_rn(activation_values[i][0], sf_inv);
                            const float2 second = __fmul2_rn(activation_values[i][1], sf_inv);
                            const uint32_t packed = nvfp4_mega::cast_into_e2m1x2_pairs(first, second);

                            // 32-byte rows (64 output channels), 32B swizzle: 2 bank groups, XOR-ed by `row / 4`
                            const auto smem_base = shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx] + i * ATOM_M * L1_OUT_BLOCK_N_BYTES;
                            const uint32_t byte_in_row = warp_idx_in_wg * (L1_OUT_BLOCK_N_BYTES / 4) + lane_idx / 4;
                            #pragma unroll
                            for (uint32_t t = 0; t < 2; ++ t) {
                                const uint32_t row = (lane_idx % 4) * 2 + t;
                                const uint32_t swizzled_byte =
                                    ((byte_in_row / kNumBankGroupBytes) ^ ((row / 4) & 1)) * kNumBankGroupBytes +
                                    byte_in_row % kNumBankGroupBytes;
                                smem_base[row * L1_OUT_BLOCK_N_BYTES + swizzled_byte] = static_cast<uint8_t>(packed >> (t * 8));
                            }

                            // SF to `l2_sf_buffer` (MN-major, UTCCP token order): byte `warp` of the N block's uint32 column.
                            // Lanes 0-3 hold tokens (2 * lane, 2 * lane + 1); consecutive tokens are 4 uint32 apart.
                            if (lane_idx < 4) {
                                const uint32_t sf_k_uint_idx = n_block_idx;
                                const uint32_t byte_idx = warp_idx_in_wg;
                                const uint32_t mn_stride = kNumSFRingTokens * static_cast<uint32_t>(sizeof(uint32_t));
                                const auto sf_base_ptr = buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
                                const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                                const auto sf_token_idx = block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(token_base_idx) + (lane_idx * 2) * 4;
                                const auto sf_addr = static_cast<uint64_t>(sf_k_uint_idx) * mn_stride + sf_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
                                sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_bits.x);
                                sf_base_ptr[sf_addr + 4 * sizeof(uint32_t)] = static_cast<uint8_t>(sf_bits.y);
                            }
                            __syncwarp();
                        }
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Store the NVFP4 payload with TMA
                        if (warp_idx_in_wg == 0) {
                            if (cute::elect_one_sync()) {
                                const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N_BYTES;
                                cute::tma_store_fence();
                                cute::SM90_TMA_STORE_2D::copy(
                                    &tensor_map_l1_output,
                                    shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                                    out_n_idx,
                                    m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                                cute::tma_store_arrive();
                            }
                            __syncwarp();
                        }
                    }
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        ptx::red_add_rel(
                            workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    } else {
                        L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx * kMaskWords), n_block_idx);

                        // Increment L1 empty count for this physical slot (one per N block)
                        ptx::red_add(
                            workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                    }
                }
                __syncwarp();
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if (not task_info.is_shared()) {
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                        ptx::red_add(
                            workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
                    }
                    __syncwarp();
                }

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                // NVFP4: apply per-expert alpha (= l2 weight global scale * H global scale) before BF16 cast;
                // the MXFP8 shared expert's scales are all inside the MMA (alpha 1, exact)
                const float l2_alpha = (kHasShared and task_info.is_shared()) ? 1.0f : __ldg(l2_alphas + task_info.local_expert_idx);
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Read the source metadata of this warp's rows before the TMEM loads to overlap the latency
                    layout::inference::TokenSrcMetadata cached_src_metadata[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            cached_src_metadata[j] = task_info.is_shared() ?
                                layout::inference::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk) :
                                *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M +
                            s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        float scaled[ATOM_M];
                        #pragma unroll
                        for (uint32_t k = 0; k < ATOM_M; ++ k)
                            scaled[k] = __uint_as_float(values[k]) * l2_alpha;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(scaled[0], scaled[1]),
                            math::cast_into_bf16_and_pack(scaled[2], scaled[3]),
                            math::cast_into_bf16_and_pack(scaled[4], scaled[5]),
                            math::cast_into_bf16_and_pack(scaled[6], scaled[7]),
                            smem_ptr
                        );
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t row_in_store = j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write into remote
                        const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        if constexpr (kTrace) {
            if (epilogue_warp_idx == 0 and lane_idx == 0)
                cta_trace[nvfp4_mega::kEpilogueDone] = nvfp4_mega::global_timer();
        }

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the reduction storage
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // 2 load stages per warp + shared FP32 RMSNorm weights (output written directly via coalesced global stores)
        constexpr uint32_t kNumRMSWeightsSmemBytes = kWithRMSNorm ? kHidden * sizeof(float) : 0;
        constexpr uint32_t kNumChunks =
            2 * kNumEpilogueWarps * kNumHiddenBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes and
            kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");
        DG_STATIC_ASSERT(2 * kNumEpilogueWarps * kNumChunkBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes,
                         "Combine buffers exceed reusable shared memory");

        // Per-warp 2-stage load buffers, followed by shared FP32 RMSNorm weights
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto smem_rms_weights = math::advance_ptr<float>(
            smem_buffer, kNumEpilogueWarps * 2 * kNumChunkBytes);
        uint32_t rms_stage_idx = 0;

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");

        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        if constexpr (kTrace) {
            if (epilogue_warp_idx == 0 and lane_idx == 0)
                cta_trace[nvfp4_mega::kAfterGridSync] = nvfp4_mega::global_timer();
        }

        // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::red_add_rel_sys(sym_buffer.map(workspace.get_combine_ready_count_ptr(sym_buffer.rank_idx), epilogue_thread_idx), uint64_t(1));

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Cache RMSNorm weights once as FP32 in shared memory for all epilogue warps
        if constexpr (kWithRMSNorm) {
            for (uint32_t i = epilogue_thread_idx; i < kHidden; i += kNumEpilogueThreads)
                smem_rms_weights[i] = static_cast<float>(rms_weights[i]);
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        }

        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        // RMSNorm keeps a token's chunks in adjacent warps of the same CTA
        constexpr uint32_t kNumWarpsPerCombineGroup = kWithRMSNorm ? kNumChunks : 1;
        constexpr uint32_t kNumCombineStride = kNumSMs * kNumEpilogueWarps;
        DG_STATIC_ASSERT(kNumCombineStride % kNumChunks == 0, "Combine stride must preserve chunk index");
        const uint32_t combine_group_idx = epilogue_warp_idx / kNumWarpsPerCombineGroup * kNumSMs + sm_idx;
        const uint32_t first_token_chunk_idx = combine_group_idx * kNumWarpsPerCombineGroup +
                                               epilogue_warp_idx % kNumWarpsPerCombineGroup;
        const uint32_t chunk_idx = first_token_chunk_idx % kNumChunks;
        const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

        for (uint32_t token_chunk_idx = first_token_chunk_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumCombineStride) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Wait for the ranks of the selected experts to finish their L2 writes
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const auto peer_ready_ptr = workspace.get_combine_ready_count_ptr(
                is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
            comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == 0); },
                             [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
            ptx::fence_async_global();

            // Move mask and load
            uint32_t mask = total_mask;
            const auto move_mask_and_load = [&](const uint32_t& i) {
                if (mask) {
                    // Shared slot goes first, then routed slots in top-k order
                    const uint32_t slot_idx = (mask >> kNumTopk) ? kNumTopk : __ffs(mask) - 1;
                    mask ^= 1 << slot_idx;

                    // Load
                    if (cute::elect_one_sync()) {
                        const auto src_ptr = math::advance_ptr<uint8_t>(
                            buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                .get_data_buffer(token_idx).get_base_ptr(),
                            chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                    }
                    __syncwarp();
                    return true;
                }
                return false;
            };

            // Load the first selection
            bool do_reduce = move_mask_and_load(load_stage_idx);

            // Accumulate all top-k contributions for this chunk in float registers
            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            while (do_reduce) {
                // Prefetch next top-k into the buffer while current is being accumulated
                do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                // Accumulate
                combine_load_barriers[load_stage_idx]->wait(combine_phase);
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                    const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                }
                cutlass::arch::fence_view_async_shared();
                combine_phase ^= load_stage_idx;
                load_stage_idx ^= 1;
            }

            float inv_rms = 1.0f;
            if constexpr (kWithRMSNorm) {
                float2 sum_sq[4] = {};
                #pragma unroll
                for (uint32_t value_idx = 0; value_idx < kNumUint4PerLane * kNumElemsPerUint4; ++ value_idx) {
                    // BF16 RMSNorm consumes the BF16-rounded combine output.
                    if constexpr (not kIsOutputFP32)
                        reduced[value_idx] = ptx::cvt_bf16x2_to_fp32x2(__float22bfloat162_rn(reduced[value_idx]));
                    sum_sq[value_idx & 3] = __ffma2_rn(reduced[value_idx], reduced[value_idx], sum_sq[value_idx & 3]);
                }
                const auto sum_01 = __fadd2_rn(sum_sq[0], sum_sq[1]);
                const auto sum_23 = __fadd2_rn(sum_sq[2], sum_sq[3]);
                const auto sum_all = __fadd2_rn(sum_01, sum_23);
                float total_sum_sq = sum_all.x + sum_all.y;
                // All lanes receive the warp sum, so any elected lane can publish it.
                total_sum_sq = math::warp_reduce_sum<32>(total_sum_sq);

                if constexpr (kNumChunks == 2) {
                    const auto rms_stage = shared_storage.reduction.sum_sq[rms_stage_idx];
                    if (cute::elect_one_sync())
                        ptx::st_shared(rms_stage + epilogue_warp_idx, total_sum_sq);
                    ptx::sync_unaligned(64, kRMSNormBarrierStartIdx + epilogue_warp_idx / 2);
                    total_sum_sq += ptx::ld_shared(rms_stage + (epilogue_warp_idx ^ 1));
                    // The next token's barrier orders these reads before this bank is reused.
                    rms_stage_idx ^= 1;
                }
                inv_rms = rsqrtf(total_sum_sq * (1.0f / kHidden) + rms_eps);
            }

            // Apply optional RMSNorm and write directly via coalesced global stores
            const auto inv_rms2 = make_float2(inv_rms, inv_rms);
            #pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                const uint32_t hidden_idx = chunk_idx * (kHidden / kNumChunks) +
                    (j * 32 + lane_idx) * (kNumElemsPerUint4 * 2);
                float2 vals[kNumElemsPerUint4];
                #pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                    vals[l] = reduced[j * kNumElemsPerUint4 + l];
                    if constexpr (kWithRMSNorm) {
                        const auto weight = ptx::ld_shared(reinterpret_cast<const float2*>(smem_rms_weights + hidden_idx + l * 2));
                        vals[l] = __fmul2_rn(__fmul2_rn(vals[l], inv_rms2), weight);
                    }
                }

                const auto dst = reinterpret_cast<output_dtype_t*>(y) + static_cast<uint64_t>(token_idx) * kHidden + hidden_idx;
                if constexpr (kIsOutputFP32) {
                    ptx::st_evict_first(dst, vals[0], vals[1], vals[2], vals[3]);
                } else {
                    uint4 casted;
                    auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        casted_bf16[l] = __float22bfloat162_rn(vals[l]);
                    ptx::st_evict_first(reinterpret_cast<uint4*>(dst), casted);
                }
            }
        }
        if constexpr (kTrace) {
            if (lane_idx == 0)
                atomicMax(cta_trace + nvfp4_mega::kCombineDone, nvfp4_mega::global_timer());
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm
