#pragma once

// Host side of the NVFP4 W4A4 Mega MoE inference port (see the kernel header for the design notes).
// Packed E2M1 tensors are handed to TMA as `float8_e4m3fn` byte views, so every K coordinate,
// box and stride below is in bytes (2 elements per byte) and the smem layouts match the FP8 kernel's.

#include <algorithm>
#include <format>
#include <torch/python.h>

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/mega_moe_inference.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

// Dispatch pull config: upstream's (3584 B packed token -> one token per warp in flight), or with
// DG_NVFP4_PULL_TOKENS=n (variant dispatch_pull2) n whole tokens per warp batch. The kernel's multi-token
// path needs one chunk per token, and the API then sizes the ring for every pool token.
static std::tuple<int, int> get_nvfp4_pull_config(const int& num_hidden_bytes) {
    auto [num_bytes_per_pull, num_pull_tokens] = mega_moe::get_pull_config(num_hidden_bytes);
    if (const int n = deep_jit::get_env<int>("DG_NVFP4_PULL_TOKENS"); n > 0) {
        DG_HOST_ASSERT(num_bytes_per_pull == num_hidden_bytes and n <= 32);
        num_pull_tokens = n;
    }
    return {num_bytes_per_pull, num_pull_tokens};
}

// Mirrors the kernel's `SharedStorage` member order and alignment; the kernel statically asserts the
// real size, and the launch always requests the full SM shared memory.
static int get_nvfp4_mega_moe_smem_size(
    const int& num_stages, const int& num_experts,
    const int& num_bytes_per_pull, const int& num_pull_tokens,
    const int& load_block_m, const int& load_block_n, const int& store_block_m,
    const int& sf_block_m, const int& sf_block_n,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const bool& with_shared = false) {
    constexpr int kAlign = 1024, kBlockKBytes = 128, kNumSFChunks = 4, kL1OutBytes = 32;
    constexpr int kNumEpilogueStages = 2, kNumScheduleStages = 2, kNumTMAStoreStages = 2;
    const int num_wgs = num_epilogue_warps / 4;
    int off = 0;
    off = align(off, kAlign) + num_experts * 4;
    off = align(off, kAlign) + num_dispatch_warps * num_pull_tokens * num_bytes_per_pull;
    off = align(off, kAlign) + std::max(num_wgs * kNumTMAStoreStages * store_block_m * kL1OutBytes,
                                        num_wgs * store_block_m * 128 * 2);
    off = align(off, kAlign) + num_stages * load_block_m * kBlockKBytes;
    off = align(off, kAlign) + num_stages * load_block_n * kBlockKBytes;
    off += num_stages * (sf_block_m + sf_block_n) * kNumSFChunks * 4;
    // Reduction union: RMSNorm sum_sq, or the shared expert L1 epilogue's warp-pair amax (float2 per 2 rows)
    off += std::max(2 * num_epilogue_warps * 4, with_shared ? num_epilogue_warps * (store_block_m / 2) * 8 : 0);
    off = align(off, 16) + kNumScheduleStages * static_cast<int>(sizeof(mega_moe::inference::TaskInfo<false>));
    off = align(off, 8) + (num_dispatch_warps + 2 * num_stages + 2 * kNumEpilogueStages +
                           2 * num_epilogue_warps + 2 * kNumScheduleStages) * 8;
    off += 4 + 256 * 4 + 64;
    return align(off, kAlign);
}

// DG_NVFP4_TRACE=1: per-CTA phase trace (16 int64 slots per SM, kernel `nvfp4_mega::TraceSlot`), fresh per launch
static torch::Tensor& nvfp4_mega_moe_trace_buffer() {
    static torch::Tensor buffer;
    return buffer;
}

static void sm100_nvfp4_mega_moe_inference(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& l1_alphas, const torch::Tensor& l2_alphas, const torch::Tensor& l2_act_scales,
    const int& num_shared_experts,
    const torch::Tensor& shared_l1_acts, const torch::Tensor& shared_l1_acts_sf,
    const torch::Tensor& shared_l2_acts, const torch::Tensor& shared_l2_acts_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& shared_l1_weights_sf, const torch::Tensor& shared_l2_weights_sf,
    const torch::Tensor& sm_locality_domains,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const bool& fast_math
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));

    // Tiling: the FP8 heuristic's BLOCK_M choice (same token counts per expert), BLOCK_K = 256 elements
    const auto [cluster_size, block_m, store_block_m, block_k_fp8, num_epilogue_threads] =
        get_block_config_for_mega_moe_inference(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens,
                                                 MmaKind::MXFP8FP4);
    DG_HOST_ASSERT(num_ring_tokens % block_m == 0);
    constexpr int block_n = 128, block_k = 256, block_k_bytes = 128, kGranK = 16, kNumSFChunks = 4;
    const int load_block_m = block_m / 2, load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, MmaKind::MXFP8FP4);
    const int num_dispatch_threads = 128, num_non_epilogue_threads = 128;
    const auto [num_bytes_per_pull, num_pull_tokens] = get_nvfp4_pull_config(hidden / 2);

    // Stages: as many as fit the SM shared memory
    constexpr int kSmemCapacity = 232448;
    int num_stages = 1;
    while (get_nvfp4_mega_moe_smem_size(num_stages + 1, num_experts, num_bytes_per_pull, num_pull_tokens,
                                        load_block_m, load_block_n, store_block_m, sf_block_m, sf_block_n,
                                        num_dispatch_threads / 32, num_epilogue_threads / 32,
                                        num_shared_experts > 0) <= kSmemCapacity)
        ++ num_stages;
    DG_HOST_ASSERT(num_stages >= 2);
    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS")) {
        printf("NVFP4 MegaMoE: tokens=%d block_m=%d store_block_m=%d sf_block_m=%d stages=%d pull=(%d,%d) ring=%d sf_ring=%d\n",
               num_tokens, block_m, store_block_m, sf_block_m, num_stages, num_bytes_per_pull, num_pull_tokens,
               num_ring_tokens, num_sf_ring_tokens);
    }

    // Byte views
    const auto as_bytes = [](const torch::Tensor& t) { return t.view(torch::kFloat8_e4m3fn); };
    const auto l1_acts_b = as_bytes(l1_acts), l2_acts_b = as_bytes(l2_acts);
    const auto l1_weights_b = as_bytes(l1_weights), l2_weights_b = as_bytes(l2_weights);

    const auto tensor_map_l1_acts = make_tma_2d_desc(
        l1_acts_b, hidden / 2, num_ring_tokens, block_k_bytes, load_block_m,
        static_cast<int>(l1_acts_b.stride(-2)), 128);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l1_acts_sf, num_sf_ring_tokens, hidden, sf_block_m, kGranK,
        1, 0, 0, false, kNumSFChunks, static_cast<int>(l1_acts_sf.stride(-1)));
    const auto tensor_map_l1_weights = make_tma_weights_3d_desc(l1_weights_b, block_k_bytes, load_block_n, 128);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l1_weights_sf, intermediate_hidden * 2, hidden, block_n, kGranK,
        num_experts_per_rank, 0, 0, false, kNumSFChunks, static_cast<int>(l1_weights_sf.stride(-1)));
    // L1 output: 64 post-SwiGLU channels = 32 bytes per row and N block, 32B swizzle
    const auto tensor_map_l1_output = make_tma_2d_desc(
        l2_acts_b, intermediate_hidden / 2, num_ring_tokens, 32, store_block_m,
        static_cast<int>(l2_acts_b.stride(-2)), 32);
    const auto tensor_map_l2_acts = make_tma_2d_desc(
        l2_acts_b, intermediate_hidden / 2, num_ring_tokens, block_k_bytes, load_block_m,
        static_cast<int>(l2_acts_b.stride(-2)), 128);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l2_acts_sf, num_sf_ring_tokens, intermediate_hidden, sf_block_m, kGranK,
        1, 0, 0, false, kNumSFChunks, static_cast<int>(l2_acts_sf.stride(-1)));
    const auto tensor_map_l2_weights = make_tma_weights_3d_desc(l2_weights_b, block_k_bytes, load_block_n, 128);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l2_weights_sf, hidden, intermediate_hidden, block_n, kGranK,
        num_experts_per_rank, 0, 0, false, kNumSFChunks, static_cast<int>(l2_weights_sf.stride(-1)));

    // Fused MXFP8 shared expert: upstream's FP8 descriptors (BLOCK_K 128 FP8 elements = 128 bytes, UE8M0 per 32,
    // one SF word per row and stage); without one, the shared maps alias the routed ones (never used)
    const bool with_shared = num_shared_experts > 0;
    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    constexpr int kSharedBlockK = 128, kSharedGranK = 32, kNumSharedSFChunks = 1;
    const auto tensor_map_shared_l1_acts = with_shared ? make_tma_2d_desc(
        shared_l1_acts, hidden, num_max_tokens_per_rank, kSharedBlockK, load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)), 128) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = with_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_acts_sf, static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        sf_block_m, kSharedGranK, 1, 0, 0, false, kNumSharedSFChunks,
        static_cast<int>(shared_l1_acts_sf.stride(-1))) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = with_shared ?
        make_tma_weights_2d_desc(shared_l1_weights, kSharedBlockK, load_block_n, 128) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = with_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden,
        block_n, kSharedGranK, 1, 0, 0, false, kNumSharedSFChunks,
        static_cast<int>(shared_l1_weights_sf.stride(-1))) : tensor_map_l1_weights_sf;
    // Post-SwiGLU FP8 output: 64 bytes per row and N block, 64B swizzle (upstream)
    const auto tensor_map_shared_l1_output = with_shared ? make_tma_2d_desc(
        shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank, block_n / 2, store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)), 64) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = with_shared ? make_tma_2d_desc(
        shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank, kSharedBlockK, load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)), 128) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = with_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_acts_sf, static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        sf_block_m, kSharedGranK, 1, 0, 0, false, kNumSharedSFChunks,
        static_cast<int>(shared_l2_acts_sf.stride(-1))) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = with_shared ?
        make_tma_weights_2d_desc(shared_l2_weights, kSharedBlockK, load_block_n, 128) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = with_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_weights_sf, hidden, shared_intermediate_hidden,
        block_n, kSharedGranK, 1, 0, 0, false, kNumSharedSFChunks,
        static_cast<int>(shared_l2_weights_sf.stride(-1))) : tensor_map_l2_weights_sf;

    // Partial-row activation maps, in BlockPhase order (routed L1/L2, then shared L1/L2)
    const torch::Tensor* act_tensors[] = {&l1_acts_b, &l2_acts_b, &shared_l1_acts, &shared_l2_acts};
    auto partial_act_maps = layout::inference::MegaMoEPartialActMaps();
    constexpr auto kRowStep = layout::inference::MegaMoEPartialActMaps::kRowStep;
    for (int phase_idx = 0; phase_idx < (with_shared ? 4 : 2); ++ phase_idx) {
        const auto& tensor = *act_tensors[phase_idx];
        for (int row_idx = 1; row_idx * kRowStep < load_block_m; ++ row_idx) {
            partial_act_maps.maps[phase_idx][row_idx - 1] = make_tma_2d_desc(
                tensor, static_cast<int>(tensor.size(1)), static_cast<int>(tensor.size(0)),
                block_k_bytes, row_idx * kRowStep, static_cast<int>(tensor.stride(0)), 128);
        }
    }

    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();

    const auto num_sms = get_num_sms_for_mega_moe_inference();
    const bool with_trace = deep_jit::get_env<int>("DG_NVFP4_TRACE") != 0;
    unsigned long long* trace_ptr = nullptr;
    if (with_trace) {
        nvfp4_mega_moe_trace_buffer() = torch::zeros({num_sms * 16}, y.options().dtype(torch::kInt64));
        trace_ptr = reinterpret_cast<unsigned long long*>(nvfp4_mega_moe_trace_buffer().data_ptr<int64_t>());
    }

    const auto kernel = jit->compile("sm100_nvfp4_mega_moe_inference", std::format(R"(
#include <deep_gemm/impls/sm100_nvfp4_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_nvfp4_mega_moe_inference_impl<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {}, {},
        {}, {}, {},
        {}, {},
        {},
        {}, false, {},
        {}
    >);
}};
)", num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        block_m, block_n, block_k,
        store_block_m,
        sf_block_m, sf_block_n,
        num_ring_tokens,
        num_sf_ring_tokens,
        num_stages,
        num_bytes_per_pull, num_pull_tokens,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_sms, num_ranks,
        to_string(activation_clamp),
        fast_math ? "true" : "false",
        with_trace ? "true" : "false",
        y.scalar_type() == torch::kFloat ? "float" : "nv_bfloat16"));

    jit->launch(
        kernel, {
            .num_smem_bytes = kSmemCapacity,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(num_dispatch_threads + num_non_epilogue_threads + num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
        },
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        l1_alphas.data_ptr<float>(),
        l2_alphas.data_ptr<float>(),
        l2_act_scales.data_ptr<float>(),
        trace_ptr,
        num_tokens,
        layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        tensor_map_l1_acts, tensor_map_l1_acts_sf,
        tensor_map_l1_weights, tensor_map_l1_weights_sf,
        tensor_map_l1_output,
        tensor_map_l2_acts, tensor_map_l2_acts_sf,
        tensor_map_l2_weights, tensor_map_l2_weights_sf,
        tensor_map_shared_l1_acts, tensor_map_shared_l1_acts_sf,
        tensor_map_shared_l1_weights, tensor_map_shared_l1_weights_sf,
        tensor_map_shared_l1_output,
        tensor_map_shared_l2_acts, tensor_map_shared_l2_acts_sf,
        tensor_map_shared_l2_weights, tensor_map_shared_l2_weights_sf,
        partial_act_maps,
        sm_locality_domains.data_ptr<uint8_t>(),
        static_cast<void*>(nullptr),
        0.0f);
}

} // namespace deep_gemm
