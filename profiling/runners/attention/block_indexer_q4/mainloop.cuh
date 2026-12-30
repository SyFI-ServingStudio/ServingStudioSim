// Adapted from DeepGEMM sm100_mqa_logits.cuh (MIT, see LICENSE.DeepGEMM) by way of
// the MXFP4 persistent scorer of the M4 study (archived with minimax-m4).
//
// The official MSA v2 Q4KV4 index-cache contract (MiniMax-AI/MSA nv_dev 8d4b5a1,
// inference/msa_v2/indexer/README.md):
// - keys: packed E2M1 [pages, 32, 64] and E4M3 scales per 16 channels in the split
//   order [pages, 2, 32, 4] (row r's four scales of K step s at byte s * 128 + r * 4);
//   128-token pages of 32 compressed keys;
// - Q: NVFP4 with one E4M3 scale per 16 channels (quantized by q4.cu's quantize_q,
//   bitwise the official recipe), K-step-split scales [2, rows * 16] uint32;
// - score of a block: FP32 max over 16 heads and its 4 keys of q . k, times
//   fp32(sm_scale) * fp32(log2 e), ranked in FP32 (use_fp16_score=False);
// - forced blocks: the first and the last 9 visible ones (init_blocks=1, local_blocks=9).
//
// Differences from the MXFP4 scorer: kind::mxf4nvf4 MMA with E4M3 scales (two TMEM
// scale columns per 128 rows and K step instead of one byte pair), K and its scales in
// separate 32-key pages, and 32-bit order-preserving ranks stored as two 16-bit planes
// per row (high halves, then low halves) for the two-pass selection in select.cuh.
#pragma once

#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/packing.cuh>
#include <deep_gemm/common/ring_pipeline.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/scheduler/sm100_mqa_logits.cuh>

#include <math_constants.h>

namespace q4_indexer {

// Forced blocks of the M4 checkpoint (sparse_init_block / sparse_local_block).
constexpr uint32_t kInitBlocks = 1;
constexpr uint32_t kLocalBlocks = 9;

// Order-preserving 32-bit image of an FP32 score; -0 is folded into +0 first, so the
// two compare equal (ties then go to the smaller block ID, as the official selection).
// Forced blocks take 0xffffffff, above every finite score.
__device__ __forceinline__ uint32_t ordered32(float s) {
    const uint32_t x = __float_as_uint(__fadd_rn(s, 0.0f));
    return x ^ ((x >> 31) ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ bool forced_block(uint32_t block, uint32_t local) {
    return block < kInitBlocks or (block <= local and block + kLocalBlocks > local);
}

__device__ __forceinline__ float sel_f32(bool p, float a, float b) {
    float d;
    asm("{ .reg .pred q; setp.ne.b32 q, %1, 0; selp.f32 %0, %2, %3, q; }" : "=f"(d) : "r"(int(p)), "f"(a), "f"(b));
    return d;
}

// tcgen05 block-scaled NVFP4 MMA: E2M1 operands, one E4M3 scale per 16 elements
// (scale_vec::4X: the four scales of a K=64 step fill one 32-bit TMEM word per row).
__device__ __forceinline__ void mma_nvf4(uint64_t a, uint64_t b, uint32_t d, uint32_t accumulate, uint32_t idesc,
                                         uint32_t sfa, uint32_t sfb) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n\t"
#else
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p;\n\t"
#endif
                 "}\n" ::"r"(d),
                 "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(sfa), "r"(sfb));
}

// Shared memory of one CTA. Scales hold both K steps: step s of row r at [s * kNumSF + r].
template <uint32_t kHeadDim, uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t UMMA_N, uint32_t kNumQStages,
          uint32_t kNumKVStages, uint32_t kNumTmemStages>
struct SharedStorage {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    static constexpr uint32_t kNumUTCCPAlignedElems = 128;
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim / 2;
    static constexpr uint32_t BLOCK_QH = BLOCK_Q * 16;
    static constexpr uint32_t kSwizzleAlignment = 8 * kNumQKBytesPerToken;
    static constexpr uint32_t kNumSFQ = deep_gemm::math::constexpr_align(UMMA_N, kNumUTCCPAlignedElems);
    static constexpr uint32_t kNumSFKV = deep_gemm::math::constexpr_align(SPLIT_KV, kNumUTCCPAlignedElems);
    static constexpr uint32_t kNumQBytesPerStage = UMMA_N * kNumQKBytesPerToken;
    static constexpr uint32_t kNumKVBytesPerStage = SPLIT_KV * kNumQKBytesPerToken;
    static constexpr uint32_t kTmaAlignment = 128;
    static_assert(UMMA_N == (BLOCK_QH + 7) / 8 * 8, "Invalid Q tile shape");
    static_assert(kNumQBytesPerStage % kSwizzleAlignment == 0 and kNumKVBytesPerStage % kSwizzleAlignment == 0,
                  "Unaligned TMA swizzling");

    alignas(kSwizzleAlignment) cutlass::float_e2m1_t smem_q[kNumQStages][kNumQBytesPerStage];
    alignas(kSwizzleAlignment) cutlass::float_e2m1_t smem_kv[kNumKVStages][kNumKVBytesPerStage];
    alignas(kTmaAlignment) uint32_t smem_sf_q[kNumQStages][2 * kNumSFQ];
    alignas(kTmaAlignment) uint32_t smem_sf_kv[kNumKVStages][2 * kNumSFKV];
    Barrier full_q_barriers[kNumQStages];
    Barrier full_sf_q_barriers[kNumQStages];
    Barrier empty_q_barriers[kNumQStages];
    Barrier full_kv_barriers[kNumKVStages];
    Barrier full_sf_kv_barriers[kNumKVStages];
    Barrier empty_kv_barriers[kNumKVStages];
    Barrier full_tmem_barriers[kNumTmemStages];
    Barrier empty_tmem_barriers[kNumTmemStages];
    uint32_t tmem_ptr_in_smem;
};

// The tensor-core pipeline rotates 128-key accumulators through math warpgroups.
// Each output is a 32-bit rank for one block (four keys), with forced IDs reserved,
// stored as a high and a low 16-bit plane of the row.
template <uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t kNumQStages, uint32_t kNumKVStages, typename MakeScheduler>
__device__ __forceinline__ void
stream_q4_scores(const uint32_t groups_per_row, const uint32_t total_q_rows, const float score_scale,
                 uint16_t *ranks, const cute::TmaDescriptor &tensor_map_q, const cute::TmaDescriptor &tensor_map_sf_q,
                 const cute::TmaDescriptor &tensor_map_kv, const cute::TmaDescriptor &tensor_map_sf_kv,
                 const MakeScheduler &make_scheduler) {
    using namespace deep_gemm;
    using qk_dtype_t = cutlass::float_e2m1_t;
    constexpr uint32_t kNumHeads = 16, kHeadDim = 128;
    constexpr uint32_t UMMA_M = 128, UMMA_K = 64;
    constexpr uint32_t UMMA_N = (BLOCK_Q * kNumHeads + 7) / 8 * 8;
    constexpr uint32_t kNumMathWarpGroups = SPLIT_KV / UMMA_M, kNumTmemStages = kNumMathWarpGroups;
    constexpr uint32_t kNumMathThreads = kNumMathWarpGroups * 128, kNumSpecializedThreads = 128;
    using Scheduler = decltype(make_scheduler(0u));
    using Storage = SharedStorage<kHeadDim, BLOCK_Q, SPLIT_KV, UMMA_N, kNumQStages, kNumKVStages, kNumTmemStages>;

    const auto sm_idx = blockIdx.x;
    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4;

    if (warp_idx == kSpecWarpStart) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_sf_q);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    }

    extern __shared__ __align__(Storage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto &smem = *reinterpret_cast<Storage *>(smem_buffer);

    static constexpr uint32_t kNumUTCCPAlignedElems = Storage::kNumUTCCPAlignedElems;
    static constexpr uint32_t BLOCK_QH = Storage::BLOCK_QH;
    static constexpr uint32_t kNumSFQ = Storage::kNumSFQ;
    static constexpr uint32_t kNumSFKV = Storage::kNumSFKV;
    static constexpr uint32_t kNumQKBytesPerToken = Storage::kNumQKBytesPerToken;
    static_assert(SPLIT_KV % kNumUTCCPAlignedElems == 0, "Invalid SPLIT_KV");

    // Two K steps: each 128 rows of scales take 4 TMEM columns per step.
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumTmemStages;
    constexpr uint32_t kNumSFQColsPerStep = kNumSFQ / 32, kNumSFKVColsPerStep = kNumSFKV / 32;
    constexpr uint32_t kNumSFQColsPerStage = 2 * kNumSFQColsPerStep;
    constexpr uint32_t kNumSFKVColsPerStage = 2 * kNumSFKVColsPerStep;
    constexpr uint32_t kNumUsedTmemCols =
        kNumAccumTmemCols + kNumQStages * kNumSFQColsPerStage + kNumKVStages * kNumSFKVColsPerStage;
    static_assert(kNumUsedTmemCols <= 512, "Too many tensor memory columns");
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumUsedTmemCols>();
    constexpr uint32_t kTmemStartColOfSFQ = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFKV = kNumAccumTmemCols + kNumQStages * kNumSFQColsPerStage;

    if (warp_idx == kSpecWarpStart + 1 and cute::elect_one_sync()) {
#pragma unroll
        for (uint32_t i = 0; i < kNumQStages; ++i) {
            smem.full_q_barriers[i].init(2);
            smem.full_sf_q_barriers[i].init(1);
            smem.empty_q_barriers[i].init(kNumMathThreads + 32);
        }
#pragma unroll
        for (uint32_t i = 0; i < kNumKVStages; ++i) {
            smem.full_kv_barriers[i].init(2);
            smem.full_sf_kv_barriers[i].init(1);
            smem.empty_kv_barriers[i].init(1);
        }
#pragma unroll
        for (uint32_t i = 0; i < kNumTmemStages; ++i) {
            smem.full_tmem_barriers[i].init(1);
            smem.empty_tmem_barriers[i].init(128);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();

    if (warp_idx == kSpecWarpStart + 2)
        cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    __syncthreads();

    RingPipeline<kNumQStages> q_pipeline;
    RingPipeline<kNumKVStages> kv_pipeline;
    RingPipeline<kNumTmemStages> tmem_pipeline;

    constexpr uint32_t kNumSpecializedRegisters = 56;
    constexpr uint32_t kNumWarpGroups = kNumMathWarpGroups + 1;
    constexpr uint32_t kNumEntryRegisters = (512 / kNumWarpGroups / 8) * 8;
    constexpr uint32_t kNumMathRegisters =
        ((kNumEntryRegisters * kNumWarpGroups - kNumSpecializedRegisters) / kNumMathWarpGroups / 8) * 8;

    const auto reuses_kv_stages = [&](const sched::MQALogitsTask &task) {
        return task.kv_shared_with_prev and task.num_kv_splits == kNumKVStages;
    };

    // Shared KV/SF producer loop; the SF producer also drives Q
    const auto produce_kv = [&]<bool kIsSFProducer>(cute::bool_constant<kIsSFProducer>) {
        auto scheduler = make_scheduler(sm_idx);
        auto &full_barriers = kIsSFProducer ? smem.full_sf_kv_barriers : smem.full_kv_barriers;
        constexpr uint32_t kNumFullTxBytes =
            kIsSFProducer ? 2 * kNumSFKV * sizeof(uint32_t) : Storage::kNumKVBytesPerStage;

        // Scale rows are (page, step) pairs of 32 words: gather four pages per step.
        const auto issue_paged_split = [&]<uint32_t kNumPagesPerSplit>(const uint32_t &kv_stage_idx,
                                                                       const int (&page_coords)[kNumPagesPerSplit]) {
            constexpr uint32_t kPageKV = SPLIT_KV / kNumPagesPerSplit;
            static_assert(kPageKV == 32 and kPageKV * kNumPagesPerSplit == SPLIT_KV, "32-key pages");
            constexpr uint32_t kNumGatherPages = kNumPagesPerSplit / 4 * 4;
            constexpr uint32_t kNumSFTMAs = 2 * (kNumGatherPages / 4 + kNumPagesPerSplit - kNumGatherPages);
            constexpr uint32_t kNumKVPagesFromSFProducer =
                kNumPagesPerSplit > 2 * kNumSFTMAs ? (kNumPagesPerSplit - kNumSFTMAs) / 2 : 0;
            constexpr uint32_t kv_page_begin = kIsSFProducer ? 0 : kNumKVPagesFromSFProducer;
            constexpr uint32_t kv_page_end = kIsSFProducer ? kNumKVPagesFromSFProducer : kNumPagesPerSplit;

            if constexpr (kIsSFProducer) {
#pragma unroll
                for (uint32_t step = 0; step < 2; ++step) {
                    uint32_t *dst = smem.smem_sf_kv[kv_stage_idx] + step * kNumSFKV;
#pragma unroll
                    for (uint32_t page_idx = 0; page_idx < kNumGatherPages; page_idx += 4) {
                        // A negative page (-1) gives negative rows: zero fill without a read.
                        const int4 rows = make_int4(
                            2 * page_coords[page_idx] + int(step), 2 * page_coords[page_idx + 1] + int(step),
                            2 * page_coords[page_idx + 2] + int(step), 2 * page_coords[page_idx + 3] + int(step));
                        ptx::tma_gather4(&tensor_map_sf_kv, smem.full_sf_kv_barriers[kv_stage_idx],
                                         dst + page_idx * kPageKV, 0, rows,
                                         static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL));
                    }
#pragma unroll
                    for (uint32_t page_idx = kNumGatherPages; page_idx < kNumPagesPerSplit; ++page_idx)
                        tma::copy<kPageKV, 1, 0>(&tensor_map_sf_kv, &smem.full_sf_kv_barriers[kv_stage_idx],
                                                 dst + page_idx * kPageKV, 0,
                                                 2 * page_coords[page_idx] + int(step));
                }
            }
            full_barriers[kv_stage_idx].arrive_and_expect_tx(kNumFullTxBytes);
#pragma unroll
            for (uint32_t page_idx = kv_page_begin; page_idx < kv_page_end; ++page_idx) {
                tma::copy<kHeadDim, kPageKV, 0, qk_dtype_t, true>(
                    &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                    smem.smem_kv[kv_stage_idx] + page_idx * kPageKV * kNumQKBytesPerToken, 0, 0, 1,
                    page_coords[page_idx]);
            }
        };

        sched::MQALogitsTask task;
        while (scheduler.next_q_block(task)) {
            const bool reuse_kv = reuses_kv_stages(task);
            if constexpr (kIsSFProducer) {
                CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
                if (cute::elect_one_sync())
                    smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1);
                __syncwarp();

                if (cute::elect_one_sync()) {
                    // K step s of every (row, head) is row s * total_q_rows + row of the scale map.
#pragma unroll
                    for (uint32_t step = 0; step < 2; ++step)
                        tma::copy<BLOCK_Q * kNumHeads, 1, 0>(&tensor_map_sf_q, &smem.full_sf_q_barriers[q_stage_idx],
                                                             smem.smem_sf_q[q_stage_idx] + step * kNumSFQ, 0,
                                                             step * total_q_rows + task.q_token_base);
                    smem.full_sf_q_barriers[q_stage_idx].arrive_and_expect_tx(2 * BLOCK_QH * sizeof(uint32_t));
                    tma::copy<kHeadDim, BLOCK_Q * kNumHeads, 0>(&tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                                                                smem.smem_q[q_stage_idx], 0,
                                                                task.q_token_base * kNumHeads);
                    smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(BLOCK_QH * kNumQKBytesPerToken);
                }
            }

#pragma unroll 1
            for (uint32_t kv_split_idx = 0; kv_split_idx < task.num_kv_splits; ++kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                if (reuse_kv) {
                    if (cute::elect_one_sync()) {
                        smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                        full_barriers[kv_stage_idx].arrive();
                    }
                    __syncwarp();
                    continue;
                }
                int page_coords[Scheduler::kNumPagesPerSplit];
                scheduler.get_kv_page_coords(task, kv_split_idx, page_coords);
                if (cute::elect_one_sync()) {
                    smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                    issue_paged_split(kv_stage_idx, page_coords);
                }
                __syncwarp();
            }
        }
    };

    if (warp_idx == kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        produce_kv(cute::true_type{});
    } else if (warp_idx == kSpecWarpStart + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        produce_kv(cute::false_type{});
    } else if (warp_idx == kSpecWarpStart + 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();

        auto utccp_required_smem_warp_transpose = [&](const uint32_t *smem_ptr) {
            uint32_t values[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i)
                values[i] = ptx::ld_shared(smem_ptr + i * 32 + lane_idx);
            __syncwarp();
            ptx::st_shared(smem_ptr + lane_idx * 4, values[0], values[1], values[2], values[3]);
        };

        auto sf_desc = mma::sm100::make_sf_desc(nullptr);

        auto scheduler = make_scheduler(sm_idx);
        sched::MQALogitsTask task;
        while (scheduler.next_q_block(task)) {
            const bool reuse_kv = reuses_kv_stages(task);
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_sf_q_barriers[q_stage_idx].wait(q_phase);
            ptx::tcgen05_after_thread_sync();

            // Both K steps lie back to back: chunk i lands at TMEM column 4 i.
#pragma unroll
            for (uint32_t i = 0; i < 2 * kNumSFQ / kNumUTCCPAlignedElems; ++i)
                utccp_required_smem_warp_transpose(smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems);
            cutlass::arch::fence_view_async_shared();
            __syncwarp();
#pragma unroll
            for (uint32_t i = 0; i < 2 * kNumSFQ / kNumUTCCPAlignedElems; ++i) {
                mma::sm100::replace_smem_desc_addr(sf_desc, smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems);
                if (cute::elect_one_sync())
                    cute::SM100_UTCCP_4x32dp128bit_1cta::copy(
                        sf_desc, kTmemStartColOfSFQ + q_stage_idx * kNumSFQColsPerStage + i * 4);
                __syncwarp();
            }
            if (cute::elect_one_sync()) {
                ptx::tcgen05_before_thread_sync();
                smem.full_q_barriers[q_stage_idx].arrive();
            }
            for (uint32_t kv_split_idx = 0; kv_split_idx < task.num_kv_splits; ++kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                smem.full_sf_kv_barriers[kv_stage_idx].wait(kv_phase);
                ptx::tcgen05_after_thread_sync();
                if (reuse_kv) {
                    if (cute::elect_one_sync()) {
                        ptx::tcgen05_before_thread_sync();
                        smem.full_kv_barriers[kv_stage_idx].arrive();
                    }
                    continue;
                }
#pragma unroll
                for (uint32_t i = 0; i < 2 * kNumSFKV / kNumUTCCPAlignedElems; ++i)
                    utccp_required_smem_warp_transpose(smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems);
                cutlass::arch::fence_view_async_shared();
                __syncwarp();
                if (cute::elect_one_sync()) {
#pragma unroll
                    for (uint32_t i = 0; i < 2 * kNumSFKV / kNumUTCCPAlignedElems; ++i) {
                        mma::sm100::replace_smem_desc_addr(sf_desc,
                                                           smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems);
                        cute::SM100_UTCCP_4x32dp128bit_1cta::copy(
                            sf_desc, kTmemStartColOfSFKV + kv_stage_idx * kNumSFKVColsPerStage + i * 4);
                    }
                    ptx::tcgen05_before_thread_sync();
                    smem.full_kv_barriers[kv_stage_idx].arrive();
                }
            }
        }
    } else if (warp_idx == kSpecWarpStart + 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        const uint32_t tmem_base = ptx::ld_shared(&smem.tmem_ptr_in_smem);
        if (cute::elect_one_sync()) {
            constexpr uint32_t kQKSwizzleMode = kHeadDim / 2;
            constexpr uint32_t kNumUMMAK = kHeadDim / UMMA_K;
            const auto instr_desc =
                cute::UMMA::make_instr_desc_block_scaled<qk_dtype_t, qk_dtype_t, float, cutlass::float_ue4m3_t,
                                                         UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            const uint32_t idesc = static_cast<uint32_t>(mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, 0, 0) >> 32);
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                smem.smem_kv[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                smem.smem_q[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo, b_desc_lo = b_desc.lo;
            constexpr uint32_t kNumKVDescPerStage = sizeof(smem.smem_kv[0]) / 16;
            constexpr uint32_t kNumQDescPerStage = sizeof(smem.smem_q[0]) / 16;
            uint32_t tmem_phase = 0;

            auto scheduler = make_scheduler(sm_idx);
            sched::MQALogitsTask task;
            while (scheduler.next_q_block(task)) {
                CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
                smem.full_q_barriers[q_stage_idx].wait(q_phase);
                ptx::tcgen05_after_thread_sync();
                const uint32_t b_desc_stage_lo = b_desc_lo + q_stage_idx * kNumQDescPerStage;
                const uint32_t tmem_sfb = tmem_base + kTmemStartColOfSFQ + q_stage_idx * kNumSFQColsPerStage;
                for (uint32_t kv_split_idx = 0; kv_split_idx < task.num_kv_splits; ++kv_split_idx) {
                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    const uint32_t a_desc_stage_lo = a_desc_lo + kv_stage_idx * kNumKVDescPerStage;
                    const uint32_t tmem_sfa = tmem_base + kTmemStartColOfSFKV + kv_stage_idx * kNumSFKVColsPerStage;
#pragma unroll
                    for (uint32_t tmem_stage_idx = 0; tmem_stage_idx < kNumMathWarpGroups; ++tmem_stage_idx) {
                        smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
                        ptx::tcgen05_after_thread_sync();
#pragma unroll
                        for (uint32_t k = 0; k < kNumUMMAK; ++k) {
                            a_desc.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, 0, kQKSwizzleMode,
                                                                         qk_dtype_t>(
                                a_desc_stage_lo, tmem_stage_idx * UMMA_M * kHeadDim, k * UMMA_K);
                            b_desc.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, 0, kQKSwizzleMode,
                                                                         qk_dtype_t>(b_desc_stage_lo, 0, k * UMMA_K);
                            mma_nvf4(a_desc, b_desc, tmem_base + tmem_stage_idx * UMMA_N, k, idesc,
                                     tmem_sfa + k * kNumSFKVColsPerStep + tmem_stage_idx * 4,
                                     tmem_sfb + k * kNumSFQColsPerStep);
                        }
                        ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
                    }
                    tmem_phase ^= 1;
                    ptx::umma_arrive_no_elect(smem.empty_kv_barriers[kv_stage_idx]);
                }
                ptx::mbarrier_arrive_count(smem.empty_q_barriers[q_stage_idx], 32);
            }
        }
    } else if (warp_idx < kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        auto scheduler = make_scheduler(sm_idx);
        uint32_t seq_k_end[BLOCK_Q];
        const auto math_warpgroup_idx = warp_idx / 4;
        const auto math_thread_idx = warp_idx * 32 + lane_idx;
        tmem_pipeline.advance(math_warpgroup_idx);

        // A row holds its high plane, then its low plane, each of groups_per_row * 32 blocks.
        const size_t plane = size_t(groups_per_row) * 32, stride = 2 * plane;
        sched::MQALogitsTask task;
        while (scheduler.next_q_block(task, seq_k_end)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);
            const bool b0 = lane_idx & 1, b1 = lane_idx & 2;
            const uint32_t row = (b0 ? 4 : 0) + (b1 ? 2 : 0);
            uint16_t *const dst_task = ranks + size_t(task.q_token_base + row) * stride +
                                       (task.kv_token_base + math_thread_idx) / 4;
            // kFast marks interior splits where every key is causal for every row, no
            // block is forced and the tile is full (prefill tiles only).
            const auto run_split = [&](const uint32_t split, auto fast_c) {
                constexpr bool kFast = decltype(fast_c)::value;
                const uint32_t key = task.kv_token_base + split * SPLIT_KV + math_thread_idx;
                CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), stage, phase);
                smem.full_tmem_barriers[stage].wait(phase);
                ptx::tcgen05_after_thread_sync();

                if constexpr (BLOCK_Q == 8) {
                    // Head maxima per row in FP32 registers, then a reduce-scatter over the
                    // quad of keys: each lane finishes rows (r, r + 1) of one block.
                    const uint32_t split_key0 = task.kv_token_base + split * SPLIT_KV;
                    const uint32_t end0 = seq_k_end[0];
                    const bool interior = kFast or split_key0 + SPLIT_KV <= end0 / 4;
                    const bool force_possible =
                        not kFast and (split_key0 == 0 or
                                       (split_key0 + SPLIT_KV - 1) / 4 + kLocalBlocks - 1 >= (end0 - 1) / 16);
                    float m[8];
#pragma unroll
                    for (int group = 0; group < 2; ++group) {
                        float all[4][16];
                        ptx::tmem_load_32dp32b<64>(stage * UMMA_N + group * 64, reinterpret_cast<uint32_t *>(all));
                        cutlass::arch::fence_view_async_tmem_load();
                        if (group == 1) {
                            ptx::tcgen05_before_thread_sync();
                            smem.empty_tmem_barriers[stage].arrive();
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float *x = all[j];
                            float a = fmaxf(fmaxf(x[0], x[1]), x[2]), b = fmaxf(fmaxf(x[3], x[4]), x[5]);
                            float c = fmaxf(fmaxf(x[6], x[7]), x[8]), d = fmaxf(fmaxf(x[9], x[10]), x[11]);
                            float e = fmaxf(fmaxf(x[12], x[13]), x[14]);
                            m[group * 4 + j] = fmaxf(fmaxf(fmaxf(a, b), c), fmaxf(fmaxf(d, e), x[15]));
                        }
                    }
                    if (not interior) {
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            if (key >= seq_k_end[i] / 4)
                                m[i] = -CUDART_INF_F;
                    }
                    // Stage 1 (xor 1): odd lanes keep rows 4..7, even lanes rows 0..3.
                    float k1[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float send = sel_f32(b0, m[j], m[4 + j]), keep = sel_f32(b0, m[4 + j], m[j]);
                        k1[j] = fmaxf(keep, __shfl_xor_sync(~0u, send, 1));
                    }
                    // Stage 2 (xor 2): lanes with bit 1 keep the upper row pair.
                    float k2[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float send = sel_f32(b1, k1[j], k1[2 + j]), keep = sel_f32(b1, k1[2 + j], k1[j]);
                        k2[j] = fmaxf(keep, __shfl_xor_sync(~0u, send, 2));
                    }
                    uint32_t r0 = ordered32(k2[0] * score_scale), r1 = ordered32(k2[1] * score_scale);
                    const uint32_t block = key / 4;
                    uint16_t *dst = dst_task + split * (SPLIT_KV / 4);
                    if constexpr (kFast) {
                        dst[0] = uint16_t(r0 >> 16);
                        dst[plane] = uint16_t(r0);
                        dst[stride] = uint16_t(r1 >> 16);
                        dst[stride + plane] = uint16_t(r1);
                    } else {
                        if (force_possible) {
                            const uint32_t e_lo = b0 ? (b1 ? seq_k_end[6] : seq_k_end[4]) : (b1 ? seq_k_end[2] : seq_k_end[0]);
                            const uint32_t e_hi = b0 ? (b1 ? seq_k_end[7] : seq_k_end[5]) : (b1 ? seq_k_end[3] : seq_k_end[1]);
                            if (forced_block(block, (e_lo - 1) / 16))
                                r0 = 0xffffffffu;
                            if (forced_block(block, (e_hi - 1) / 16))
                                r1 = 0xffffffffu;
                        }
                        if (key / 128 < groups_per_row) {
                            if (row < task.num_q_tokens) {
                                dst[0] = uint16_t(r0 >> 16);
                                dst[plane] = uint16_t(r0);
                            }
                            if (row + 1 < task.num_q_tokens) {
                                dst[stride] = uint16_t(r1 >> 16);
                                dst[stride + plane] = uint16_t(r1);
                            }
                        }
                    }
                } else {
                    // Each 64-column load covers four rows. Keep at most four rows live,
                    // including for the single-row verify tail.
#pragma unroll
                    for (int group = 0; group < int(BLOCK_Q + 3) / 4; ++group) {
                        float all[4][16];
                        if (4 * group + 4 <= int(BLOCK_Q))
                            ptx::tmem_load_32dp32b<64>(stage * UMMA_N + group * 64, reinterpret_cast<uint32_t *>(all));
                        else
                            ptx::tmem_load_32dp32b<16>(stage * UMMA_N + group * 64, reinterpret_cast<uint32_t *>(all));
                        cutlass::arch::fence_view_async_tmem_load();
                        if (group == int(BLOCK_Q - 1) / 4) {
                            ptx::tcgen05_before_thread_sync();
                            smem.empty_tmem_barriers[stage].arrive();
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i = group * 4 + j;
                            if (i >= int(BLOCK_Q))
                                continue;
                            const float *x = all[j];
                            float a = fmaxf(fmaxf(x[0], x[1]), x[2]), b = fmaxf(fmaxf(x[3], x[4]), x[5]);
                            float c = fmaxf(fmaxf(x[6], x[7]), x[8]), d = fmaxf(fmaxf(x[9], x[10]), x[11]);
                            float e = fmaxf(fmaxf(x[12], x[13]), x[14]);
                            float mx = fmaxf(fmaxf(fmaxf(a, b), c), fmaxf(fmaxf(d, e), x[15]));
                            const uint32_t end = seq_k_end[i];
                            if (key >= end / 4)
                                mx = -CUDART_INF_F;
                            mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
                            mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
                            const uint32_t block = key / 4;
                            const uint32_t rank =
                                forced_block(block, (end - 1) / 16) ? 0xffffffffu : ordered32(mx * score_scale);
                            if (lane_idx % 4 == 0 and key / 128 < groups_per_row and uint32_t(i) < task.num_q_tokens) {
                                uint16_t *p = ranks + size_t(task.q_token_base + i) * stride + block;
                                p[0] = uint16_t(rank >> 16);
                                p[plane] = uint16_t(rank);
                            }
                        }
                    }
                }
            };
            uint32_t lo = 0, hi = 0;
            if constexpr (BLOCK_Q == 8) {
                // Fast splits: [lo, hi) are interior for row 0 and end before the first
                // forced local block of row 0 (later rows' forced blocks lie further right).
                const int S = SPLIT_KV, kvb = int(task.kv_token_base), end0 = int(seq_k_end[0]);
                const int n_int = end0 / 4 >= kvb ? (end0 / 4 - kvb) / S : 0;
                const int first_local = max((end0 - 1) / 16 - int(kLocalBlocks) + 1, 0);
                const int T = 4 * first_local + 1 - S - kvb;
                const int f_start = T <= 0 ? 0 : (T + S - 1) / S;
                lo = kvb == 0 ? min(1u, task.num_kv_splits) : 0u;
                int h = min(min(n_int, f_start), int(task.num_kv_splits));
                if (task.num_q_tokens != BLOCK_Q)
                    h = 0;
                hi = uint32_t(max(h, int(lo)));
            }
            for (uint32_t split = 0; split < lo; ++split)
                run_split(split, cute::false_type{});
            for (uint32_t split = lo; split < hi; ++split)
                run_split(split, cute::true_type{});
            for (uint32_t split = hi; split < task.num_kv_splits; ++split)
                run_split(split, cute::false_type{});
            cutlass::arch::fence_view_async_shared();
            smem.empty_q_barriers[q_stage_idx].arrive();
        }

        cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
        if (warp_idx == 0)
            cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
    }
}

} // namespace q4_indexer
