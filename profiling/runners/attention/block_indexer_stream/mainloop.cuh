// Adapted from DeepGEMM sm100_mqa_logits.cuh (MIT, see LICENSE.DeepGEMM).
#pragma once

#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/packing.cuh>
#include <deep_gemm/common/ring_pipeline.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/layout/mqa_logits.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/scheduler/sm100_mqa_logits.cuh>
#include "../block_indexer_native/mma.cuh"

#ifndef INDEXER_STAGE
#define INDEXER_STAGE 4
#endif

// Optional trace records one timeline per physical warp. Its binary is separate
// from the timing build and has no writes in the normal serving path.
template <class Scheduler> __device__ inline void stream_stamp(Scheduler const &scheduler, int slot) {
#ifdef STREAM_TRACE
    if ((threadIdx.x & 31) == 0) {
        auto *p = scheduler.shape.trace;
        auto i = (size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * 5 + slot;
        if (slot != 2 || p[i] == 0)
            p[i] = block_indexer::timer();
    }
#endif
}

namespace deep_gemm {

// The tensor-core pipeline rotates 128-key accumulators through math warpgroups.
// Each output is a sortable 16-bit rank for four keys, with forced IDs reserved.
template <uint32_t kNumHeads, uint32_t kHeadDim, uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t UMMA_N,
          uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumTmemStages,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads, typename qk_dtype_t,
          typename MakeScheduler, uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_DEVICE void
stream_block_scores(const uint32_t groups_per_row, unsigned *ranks,
                    const cute::TmaDescriptor &tensor_map_q, const cute::TmaDescriptor &tensor_map_sf_q,
                    const cute::TmaDescriptor &tensor_map_kv,
                    const cute::TmaDescriptor &tensor_map_sf_kv, const MakeScheduler &make_scheduler) {
    constexpr bool kIsFP4 = cute::is_same_v<qk_dtype_t, cutlass::float_e2m1_t>;
    using Scheduler = decltype(make_scheduler(0u));

    const auto sm_idx = blockIdx.x;
    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4;

    stream_stamp(make_scheduler(sm_idx), 0);
    if (warp_idx == kSpecWarpStart) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_sf_q);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    }

    using SharedStorage =
        layout::MQALogitsSharedStorage<kNumHeads, kHeadDim, BLOCK_Q, SPLIT_KV, UMMA_N, kNumQStages,
                                       kNumKVStages, kNumTmemStages, qk_dtype_t>;
#if INDEXER_STAGE == 2 || INDEXER_STAGE == 3
    // Keep diagnostic arithmetic and loads observable to ptxas. One private
    // shared word per consumer lane prevents bank conflicts in this control.
    __shared__ volatile float sink[kNumMathThreads];
#endif
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto &smem = *reinterpret_cast<SharedStorage *>(smem_buffer);

    static constexpr uint32_t kNumUTCCPAlignedElems = SharedStorage::kNumUTCCPAlignedElems;
    static constexpr uint32_t UMMA_M = 128;
    static constexpr uint32_t BLOCK_QH = SharedStorage::BLOCK_QH;
    static constexpr uint32_t UMMA_K = kIsFP4 ? 64 : 32;
    static constexpr uint32_t kNumSFQ = SharedStorage::kNumSFQ;
    static constexpr uint32_t kNumSFKV = SharedStorage::kNumSFKV;
    static constexpr uint32_t kNumQKBytesPerToken = SharedStorage::kNumQKBytesPerToken;
    DG_STATIC_ASSERT(kNumSpecializedThreads == 128 and kNumMathThreads % 128 == 0, "Invalid threads");
    DG_STATIC_ASSERT(SPLIT_KV == kNumMathWarpGroups * UMMA_M and SPLIT_KV % kNumUTCCPAlignedElems == 0,
                     "Invalid `SPLIT_KV`");
    DG_STATIC_ASSERT(kNumTmemStages == kNumMathWarpGroups, "TMEM stages must match math warp groups");

    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumTmemStages;
    constexpr uint32_t kNumSFQColsPerStage = kNumSFQ / 32;
    constexpr uint32_t kNumSFKVColsPerStage = kNumSFKV / 32;
    constexpr uint32_t kNumTmemCols =
        utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumQStages * kNumSFQColsPerStage +
                                         kNumKVStages * kNumSFKVColsPerStage>();
    constexpr uint32_t kTmemStartColOfSFQ = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFKV = kNumAccumTmemCols + kNumQStages * kNumSFQColsPerStage;
    DG_STATIC_ASSERT(kNumTmemCols <= 512, "Too many tensor memory");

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

    stream_stamp(make_scheduler(sm_idx), 1);
    RingPipeline<kNumQStages> q_pipeline;
    RingPipeline<kNumKVStages> kv_pipeline;
    RingPipeline<kNumTmemStages> tmem_pipeline;

    constexpr uint32_t kNumSpecializedRegisters = 56;
    constexpr uint32_t kNumWarpGroups = kNumMathWarpGroups + kNumSpecializedThreads / 128;
    constexpr uint32_t kNumEntryRegisters = (512 / kNumWarpGroups / 8) * 8;
    constexpr uint32_t kNumMathRegisters = ((kNumEntryRegisters * kNumWarpGroups -
                                             kNumSpecializedRegisters * (kNumSpecializedThreads / 128)) /
                                            kNumMathWarpGroups / 8) *
                                           8;
    DG_STATIC_ASSERT(kNumMathRegisters * kNumMathWarpGroups +
                             kNumSpecializedRegisters * (kNumSpecializedThreads / 128) <=
                         kNumEntryRegisters * kNumWarpGroups,
                     "Register reconfiguration exceeds the CTA entry pool");

    // Reuse a full KV ring when consecutive tasks share the same splits
    const auto reuses_kv_stages = [&](const sched::MQALogitsTask &task) {
        return task.kv_shared_with_prev and task.num_kv_splits == kNumKVStages;
    };

    // Shared KV/SF producer loop; the SF producer also drives Q
    const auto produce_kv = [&]<bool kIsSFProducer>(cute::bool_constant<kIsSFProducer>) {
        auto scheduler = make_scheduler(sm_idx);
        auto &full_barriers = kIsSFProducer ? smem.full_sf_kv_barriers : smem.full_kv_barriers;
        constexpr uint32_t kNumFullTxBytes =
            kIsSFProducer ? kNumSFKV * sizeof(uint32_t) : SharedStorage::kNumKVBytesPerStage;

        // Gather SF pages in fours where possible and share KV loads between producers
        const auto issue_paged_split = [&]<uint32_t kNumPagesPerSplit>(
                                           const uint32_t &kv_stage_idx,
                                           const int (&page_coords)[kNumPagesPerSplit]) {
            constexpr uint32_t kPageKV = SPLIT_KV / kNumPagesPerSplit;
            DG_STATIC_ASSERT(kPageKV * kNumPagesPerSplit == SPLIT_KV,
                             "KV split must contain whole pages");
            constexpr uint32_t kNumGatherPages = kNumPagesPerSplit / 4 * 4;
            constexpr uint32_t kNumSFTMAs = kNumGatherPages / 4 + kNumPagesPerSplit - kNumGatherPages;
            constexpr uint32_t kNumKVPagesFromSFProducer =
                kNumPagesPerSplit > 2 * kNumSFTMAs ? (kNumPagesPerSplit - kNumSFTMAs) / 2 : 0;
            constexpr uint32_t kv_page_begin = kIsSFProducer ? 0 : kNumKVPagesFromSFProducer;
            constexpr uint32_t kv_page_end =
                kIsSFProducer ? kNumKVPagesFromSFProducer : kNumPagesPerSplit;

            if constexpr (kIsSFProducer) {
#pragma unroll
                for (uint32_t page_idx = 0; page_idx < kNumGatherPages; page_idx += 4) {
                    const int4 page_coord_vec =
                        make_int4(page_coords[page_idx], page_coords[page_idx + 1],
                                  page_coords[page_idx + 2], page_coords[page_idx + 3]);
                    ptx::tma_gather4(&tensor_map_sf_kv, smem.full_sf_kv_barriers[kv_stage_idx],
                                     smem.smem_sf_kv[kv_stage_idx] + page_idx * kPageKV, 0,
                                     page_coord_vec,
                                     static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL));
                }
#pragma unroll
                for (uint32_t page_idx = kNumGatherPages; page_idx < kNumPagesPerSplit; ++page_idx) {
                    tma::copy<kPageKV, 1, 0>(&tensor_map_sf_kv, &smem.full_sf_kv_barriers[kv_stage_idx],
                                             smem.smem_sf_kv[kv_stage_idx] + page_idx * kPageKV, 0,
                                             page_coords[page_idx]);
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
                    tma::copy<BLOCK_Q * kNumHeads, 1, 0>(
                        &tensor_map_sf_q, &smem.full_sf_q_barriers[q_stage_idx],
                        smem.smem_sf_q[q_stage_idx], 0, task.q_token_base);
                    smem.full_sf_q_barriers[q_stage_idx].arrive_and_expect_tx(BLOCK_QH *
                                                                              sizeof(uint32_t));
                    tma::copy<kHeadDim, BLOCK_Q * kNumHeads, 0>(
                        &tensor_map_q, &smem.full_q_barriers[q_stage_idx], smem.smem_q[q_stage_idx], 0,
                        task.q_token_base * kNumHeads);
                    smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(BLOCK_QH *
                                                                           kNumQKBytesPerToken);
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

                // Resolve page coordinates while the stage may still be busy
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
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&smem.tmem_ptr_in_smem) == 0);

        auto utccp_required_smem_warp_transpose = [&](const uint32_t *smem_ptr) {
            DG_STATIC_ASSERT(kNumUTCCPAlignedElems == 128, "Invalid aligned elements");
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
            // UTCCP overwrites TMEM columns read by the previous MMA using this stage
            ptx::tcgen05_after_thread_sync();

#pragma unroll
            for (uint32_t i = 0; i < kNumSFQ / kNumUTCCPAlignedElems; ++i) {
                auto smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                utccp_required_smem_warp_transpose(smem_ptr);
            }
            // Every lane fences its own stores before the elected lane issues the async-proxy read
            cutlass::arch::fence_view_async_shared();
            __syncwarp();
#pragma unroll
            for (uint32_t i = 0; i < kNumSFQ / kNumUTCCPAlignedElems; ++i) {
                auto smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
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
                    // SF remains in TMEM; do not transpose the already-transposed SMEM again.
                    if (cute::elect_one_sync()) {
                        ptx::tcgen05_before_thread_sync();
                        smem.full_kv_barriers[kv_stage_idx].arrive();
                    }
                    continue;
                }

#pragma unroll
                for (uint32_t i = 0; i < kNumSFKV / kNumUTCCPAlignedElems; ++i) {
                    auto smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                    utccp_required_smem_warp_transpose(smem_ptr);
                }
                cutlass::arch::fence_view_async_shared();
                __syncwarp();

                if (cute::elect_one_sync()) {
#pragma unroll
                    for (uint32_t i = 0; i < kNumSFKV / kNumUTCCPAlignedElems; ++i) {
                        auto smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                        mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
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

        // Load the allocated TMEM base to keep derived addresses in uniform registers
        const uint32_t tmem_base = ptx::ld_shared(&smem.tmem_ptr_in_smem);
        DG_TRAP_ONLY_DEVICE_ASSERT(tmem_base == 0);
        if (cute::elect_one_sync()) {
            using mma_op_t =
                cute::conditional_t<kIsFP4, ptx::SM100_MMA_MXF4_SS, ptx::SM100_MMA_MXF8F6F4_SS>;
            DG_STATIC_ASSERT((not kIsFP4 and kHeadDim == 32) or kHeadDim == 64 or kHeadDim == 128,
                             "Invalid head dim");
            constexpr uint32_t kPackFactor = get_smem_pack_factor<qk_dtype_t>();
            constexpr uint32_t kQKSwizzleMode = kHeadDim / kPackFactor;
            constexpr uint32_t kNumUMMAK = kHeadDim / UMMA_K;
            // Advance descriptor low words by each stage's fixed offset
            const auto instr_desc =
                cute::UMMA::make_instr_desc_block_scaled<qk_dtype_t, qk_dtype_t, float,
                                                         cutlass::float_ue8m0_t, UMMA_M, UMMA_N,
                                                         cute::UMMA::Major::K, cute::UMMA::Major::K>();
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                smem.smem_kv[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                smem.smem_q[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo, b_desc_lo = b_desc.lo;
            constexpr uint32_t kNumKVDescPerStage = sizeof(smem.smem_kv[0]) / 16;
            constexpr uint32_t kNumQDescPerStage = sizeof(smem.smem_q[0]) / 16;
            uint64_t runtime_instr_descs[kNumUMMAK];
#pragma unroll
            for (uint32_t k = 0; k < kNumUMMAK; ++k)
                runtime_instr_descs[k] = mma::sm100::make_runtime_instr_desc_with_sf_id(
                    instr_desc, k * kPackFactor, k * kPackFactor);
            // With one TMEM stage per math warpgroup the ring is walked exactly once per KV split
            uint32_t tmem_phase = 0;

            auto scheduler = make_scheduler(sm_idx);
            sched::MQALogitsTask task;
            while (scheduler.next_q_block(task)) {
                CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
                smem.full_q_barriers[q_stage_idx].wait(q_phase);
                ptx::tcgen05_after_thread_sync();
                const uint32_t b_desc_stage_lo = b_desc_lo + q_stage_idx * kNumQDescPerStage;
                const uint32_t tmem_sfb =
                    tmem_base + kTmemStartColOfSFQ + q_stage_idx * kNumSFQColsPerStage;
                for (uint32_t kv_split_idx = 0; kv_split_idx < task.num_kv_splits; ++kv_split_idx) {
                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    // The fence after the first empty-TMEM wait also orders this data
                    smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    const uint32_t a_desc_stage_lo = a_desc_lo + kv_stage_idx * kNumKVDescPerStage;
                    const uint32_t tmem_sfa =
                        tmem_base + kTmemStartColOfSFKV + kv_stage_idx * kNumSFKVColsPerStage;
#pragma unroll
                    for (uint32_t tmem_stage_idx = 0; tmem_stage_idx < kNumMathWarpGroups;
                         ++tmem_stage_idx) {
                        smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
                        ptx::tcgen05_after_thread_sync();

#pragma unroll
                        for (uint32_t k = 0; k < kNumUMMAK; ++k) {
                            a_desc.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, 0,
                                                                         kQKSwizzleMode, qk_dtype_t>(
                                a_desc_stage_lo, tmem_stage_idx * UMMA_M * kHeadDim, k * UMMA_K);
                            b_desc.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, 0,
                                                                         kQKSwizzleMode, qk_dtype_t>(
                                b_desc_stage_lo, 0, k * UMMA_K);
                            if constexpr (INDEXER_STAGE >= 1)
                                mma_op_t::fma(a_desc, b_desc, tmem_base + tmem_stage_idx * UMMA_N, k,
                                              runtime_instr_descs[k], tmem_sfa + tmem_stage_idx * 4,
                                              tmem_sfb);
                        }
                        ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
                    }
                    tmem_phase ^= 1;
                    ptx::umma_arrive_no_elect(smem.empty_kv_barriers[kv_stage_idx]);
                }
                // Count the MMA warp here; math threads release Q after all MMAs complete
                ptx::mbarrier_arrive_count(smem.empty_q_barriers[q_stage_idx], 32);
            }
        }
    } else if (warp_idx < kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        auto scheduler = make_scheduler(sm_idx);
        uint32_t seq_k_end[BLOCK_Q];
        const auto math_warpgroup_idx = warp_idx / 4;
        const auto math_thread_idx = warp_idx * 32 + lane_idx;
        DG_STATIC_ASSERT(kNumMathWarpGroups <= kNumTmemStages, "Math warp groups exceed TMEM stages");
        tmem_pipeline.advance(math_warpgroup_idx);

        DG_STATIC_ASSERT(kNumHeads % 4 == 0, "Head count must be a multiple of 4");
        DG_STATIC_ASSERT(8 <= UMMA_N and UMMA_N <= 256, "Invalid UMMA_N for MMA");

        sched::MQALogitsTask task;
        while (scheduler.next_q_block(task, seq_k_end)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);
            for (uint32_t split = 0; split < task.num_kv_splits; ++split) {
                const uint32_t key = task.kv_token_base + split * SPLIT_KV + math_thread_idx;
                CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), stage, phase);
                smem.full_tmem_barriers[stage].wait(phase);
                ptx::tcgen05_after_thread_sync();
                stream_stamp(scheduler, 2);
                if constexpr (INDEXER_STAGE < 2) {
                    ptx::tcgen05_before_thread_sync();
                    smem.empty_tmem_barriers[stage].arrive();
                    continue;
                }
// Each 64-column load covers four rows. Keep at most four
// rows live, including for the single-row verify tail.
#pragma unroll
                for (int group = 0; group < (BLOCK_Q + 3) / 4; ++group) {
                    float all[4][16];
                    if (4 * group + 4 <= BLOCK_Q)
                        ptx::tmem_load_32dp32b<64>(stage * UMMA_N + group * 64,
                                                   reinterpret_cast<unsigned *>(all));
                    else
                        ptx::tmem_load_32dp32b<16>(stage * UMMA_N + group * 64,
                                                   reinterpret_cast<unsigned *>(all));
                    cutlass::arch::fence_view_async_tmem_load();
                    if (group == (BLOCK_Q - 1) / 4) {
                        ptx::tcgen05_before_thread_sync();
                        smem.empty_tmem_barriers[stage].arrive();
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int i = group * 4 + j;
                        if (i >= BLOCK_Q)
                            continue;
                        const float *x = all[j];
#if INDEXER_STAGE == 2
                        sink[math_thread_idx] = x[0];
                        continue;
#endif
                        float a = fmaxf(fmaxf(x[0], x[1]), x[2]), b = fmaxf(fmaxf(x[3], x[4]), x[5]);
                        float c = fmaxf(fmaxf(x[6], x[7]), x[8]), d = fmaxf(fmaxf(x[9], x[10]), x[11]);
                        float e = fmaxf(fmaxf(x[12], x[13]), x[14]);
                        float m = fmaxf(fmaxf(fmaxf(a, b), c), fmaxf(fmaxf(d, e), x[15]));
                        int end = seq_k_end[i];
                        if (key >= end / 4)
                            m = -CUDART_INF_F;
                        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
#if INDEXER_STAGE == 3
                        sink[math_thread_idx] = m;
                        continue;
#endif
                        const int block = key / 4, local = (end - 1) / 16;
                        unsigned rank =
                            (block == 0 || block == local) ? 65535u : block_indexer::ordered(m);
                        if (lane_idx % 4 == 0 && key / 128 < groups_per_row && i < task.num_q_tokens)
                            reinterpret_cast<unsigned short *>(
                                ranks)[size_t(task.q_token_base + i) * groups_per_row * 32 + block] =
                                rank;
                    }
                }
            }
            stream_stamp(scheduler, 3);
            cutlass::arch::fence_view_async_shared();
            smem.empty_q_barriers[q_stage_idx].arrive();
        }

        cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
        if (warp_idx == 0)
            cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
    }
    stream_stamp(make_scheduler(sm_idx), 4);
}

} // namespace deep_gemm
