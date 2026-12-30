// ---- NVFP4 W4A4 Mega MoE inference (MiniMax-M4 port; inserted by nvfp4_port.py) ----

// Buffer views: x, x_sf, x_scales, topk_idx, topk_weights, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, then the fused
// MXFP8 shared expert's shared_x (FP8 tokens), shared_x_sf (UE8M0 per 32, the kernel's per-block transposed
// layout), shared_l2_acts, shared_l2_acts_sf (empty without a shared expert)
using Nvfp4MegaMoEBufferViews = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                           torch::Tensor>;

static std::tuple<int64_t, std::function<Nvfp4MegaMoEBufferViews(const torch::Tensor&)>>
get_symm_buffer_size_for_nvfp4_mega_moe_inference(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_shared_experts) {
    DG_HOST_ASSERT(num_ranks > 0 and num_ranks <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts <= layout::inference::MegaMoESignals::kNumMaxExperts);
    DG_HOST_ASSERT(num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_experts / num_ranks <= layout::inference::MegaMoESignals::kNumMaxExpertsPerRank);
    DG_HOST_ASSERT(num_max_tokens_per_rank >= 0 and num_max_tokens_per_rank <=
                   layout::inference::MegaMoESignals::kNumMaxSharedL2Blocks * layout::inference::kMinCandidateBlockM);
    DG_HOST_ASSERT(num_topk >= 0 and num_topk <= num_experts);
    // 256-element K blocks for both GEMMs
    DG_HOST_ASSERT(hidden % 256 == 0 and intermediate_hidden % 256 == 0);
    DG_HOST_ASSERT(num_shared_experts >= 0 and num_shared_experts <= std::numeric_limits<int>::max() / intermediate_hidden);
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    const auto num_sms = get_num_sms_for_mega_moe_inference();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens = num_max_tokens_per_rank * num_ranks * num_active_topk;

    int num_ring_tokens = 0;
    for (const auto& block_m: layout::inference::kCandidateBlockM) {
        const auto num_pool_blocks = ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
        const auto num_live_pool_blocks = mega_moe::inference::get_num_max_live_pool_blocks(
            num_pool_blocks, num_sms, hidden, intermediate_hidden);
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    num_ring_tokens = math::align(num_ring_tokens, layout::inference::kLCMCandidateBlockM);
    if (std::get<1>(deep_gemm::get_nvfp4_pull_config(hidden / 2)) > 1) {
        num_ring_tokens = std::max(num_ring_tokens, layout::inference::get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank));
    }
    DG_HOST_ASSERT(num_ring_tokens <=
                   layout::inference::MegaMoESignals::kNumMaxRingBlocks * layout::inference::kMinCandidateBlockM);

    int num_sf_ring_tokens = 0;
    for (auto block_m: layout::inference::kCandidateBlockM)
        num_sf_ring_tokens = std::max(num_sf_ring_tokens, layout::inference::get_num_sf_ring_tokens(num_ring_tokens, block_m));
    DG_HOST_ASSERT(num_sf_ring_tokens % 4 == 0);

    const auto mega_buffer = layout::inference::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, num_sf_ring_tokens, true, num_shared_experts, /*nvfp4=*/ true);

    // `x_sf` is K-major (one int = 4 E4M3 SFs per 64 elements); ring SFs are M-major
    auto slice = [=](const torch::Tensor& buffer) {
        const auto at = [&](const layout::inference::Buffer& b) {
            return math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(b.base));
        };
        const auto opts = [&](const at::ScalarType& t) { return torch::TensorOptions().dtype(t).device(buffer.device()); };
        auto x = torch::from_blob(at(mega_buffer.input_token_buffer), {num_max_tokens_per_rank, hidden / 2}, opts(torch::kInt8));
        auto x_sf = torch::from_blob(at(mega_buffer.input_sf_buffer), {num_max_tokens_per_rank, hidden / 64}, opts(torch::kInt));
        auto x_scales = torch::from_blob(at(mega_buffer.input_x_scales_buffer), {num_max_tokens_per_rank}, opts(torch::kFloat32));
        auto topk_idx = torch::from_blob(at(mega_buffer.input_topk_idx_buffer), {num_max_tokens_per_rank, num_topk}, opts(torch::kInt64));
        auto topk_weights = torch::from_blob(at(mega_buffer.input_topk_weights_buffer), {num_max_tokens_per_rank, num_topk}, opts(torch::kFloat32));
        auto l1_acts = torch::from_blob(at(mega_buffer.l1_token_buffer), {num_ring_tokens, hidden / 2}, opts(torch::kInt8));
        auto l1_acts_sf = torch::from_blob(at(mega_buffer.l1_sf_buffer), {num_sf_ring_tokens, hidden / 64},
                                           {1, num_sf_ring_tokens}, opts(torch::kInt));
        auto l2_acts = torch::from_blob(at(mega_buffer.l2_token_buffer), {num_ring_tokens, intermediate_hidden / 2}, opts(torch::kInt8));
        auto l2_acts_sf = torch::from_blob(at(mega_buffer.l2_sf_buffer), {num_sf_ring_tokens, intermediate_hidden / 64},
                                           {1, num_sf_ring_tokens}, opts(torch::kInt));
        const auto num_shared_sf_tokens = layout::inference::get_num_max_shared_sf_tokens(num_max_tokens_per_rank);
        const bool with_shared = num_shared_experts > 0;
        auto shared_x = with_shared ? torch::from_blob(at(mega_buffer.shared_l1_token_buffer), {num_max_tokens_per_rank, hidden},
                                                       opts(torch::kFloat8_e4m3fn)) : torch::Tensor();
        auto shared_x_sf = with_shared ? torch::from_blob(at(mega_buffer.shared_l1_sf_buffer), {num_shared_sf_tokens, hidden / 128},
                                                          {1, num_shared_sf_tokens}, opts(torch::kInt)) : torch::Tensor();
        auto shared_l2_acts = with_shared ? torch::from_blob(at(mega_buffer.shared_l2_token_buffer),
                                                             {num_max_tokens_per_rank, shared_intermediate_hidden},
                                                             opts(torch::kFloat8_e4m3fn)) : torch::Tensor();
        auto shared_l2_acts_sf = with_shared ? torch::from_blob(at(mega_buffer.shared_l2_sf_buffer),
                                                                {num_shared_sf_tokens, shared_intermediate_hidden / 128},
                                                                {1, num_shared_sf_tokens}, opts(torch::kInt)) : torch::Tensor();
        return std::make_tuple(x, x_sf, x_scales, topk_idx, topk_weights, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf,
                               shared_x, shared_x_sf, shared_l2_acts, shared_l2_acts_sf);
    };
    return {mega_buffer.get_num_bytes(), slice};
}

// Weights: packed E2M1 int8 `[E, N, K / 2]` (L1 gate/up packed-interleaved), SF int `[E, N, K / 64]` MN-major
// (UTCCP-transposed). Scales: per local expert FP32 `l1_alphas` (x global * w13 global), `l2_alphas`
// (w2 global * H global) and `l2_act_scales` (1 / H global). Optional fused MXFP8 shared expert as upstream's
// `fp8_fp4_mega_moe_inference` takes it: E4M3 `[2 * S * I, H]` (gate/up interleaved with granularity 8) and
// `[H, S * I]`, packed UE8M0 SF int `[N, K / 128]` MN-major (UTCCP-transposed); its tokens are `shared_x` / `shared_x_sf`.
static void nvfp4_mega_moe_inference(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const torch::Tensor& l1_alphas, const torch::Tensor& l2_alphas, const torch::Tensor& l2_act_scales,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;
    const auto num_tokens = static_cast<int>(y.size(0));
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp > 0);

    DG_HOST_ASSERT(l1_weights.dim() == 3 and l2_weights.dim() == 3);
    DG_HOST_ASSERT(l1_weights.scalar_type() == torch::kInt8 and l2_weights.scalar_type() == torch::kInt8);
    DG_HOST_ASSERT(l1_weights.is_contiguous() and l2_weights.is_contiguous());
    const auto num_experts_per_rank = static_cast<int>(l1_weights.size(0));
    const auto intermediate_hidden = static_cast<int>(l1_weights.size(1)) / 2;
    const auto hidden = static_cast<int>(l1_weights.size(2)) * 2;
    DG_HOST_ASSERT(l2_weights.size(0) == num_experts_per_rank and l2_weights.size(1) == hidden and
                   l2_weights.size(2) * 2 == intermediate_hidden);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(y.scalar_type() == torch::kBFloat16 and y.is_contiguous() and y.size(1) == hidden);

    // SF: int, `[E, MN, K / 64]`, MN-major with a TMA-aligned MN stride
    for (const auto& [sf, mn, k]: {std::make_tuple(l1_weights_sf, intermediate_hidden * 2, hidden),
                                   std::make_tuple(l2_weights_sf, hidden, intermediate_hidden)}) {
        DG_HOST_ASSERT(sf.scalar_type() == torch::kInt and sf.dim() == 3);
        DG_HOST_ASSERT(sf.size(0) == num_experts_per_rank and sf.size(1) == mn and sf.size(2) == k / 64);
        DG_HOST_ASSERT(sf.stride(1) == 1 and sf.stride(2) >= mn and sf.stride(0) == sf.stride(2) * sf.size(2));
    }
    for (const auto& t: {l1_alphas, l2_alphas, l2_act_scales}) {
        DG_HOST_ASSERT(t.scalar_type() == torch::kFloat32 and t.is_contiguous() and t.numel() == num_experts_per_rank);
        DG_HOST_ASSERT(t.device() == y.device());
    }
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
    }

    // Fused MXFP8 shared expert (upstream's checks)
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());
    int num_shared_experts = 0;
    torch::Tensor shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf;
    if (shared_l1_weights_tuple_opt.has_value()) {
        std::tie(shared_l1_weights, shared_l1_weights_sf) = shared_l1_weights_tuple_opt.value();
        std::tie(shared_l2_weights, shared_l2_weights_sf) = shared_l2_weights_tuple_opt.value();
        DG_HOST_ASSERT(shared_l1_weights.dim() == 2 and shared_l2_weights.dim() == 2);
        DG_HOST_ASSERT(shared_l1_weights.is_contiguous() and shared_l2_weights.is_contiguous());
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kFloat8_e4m3fn and
                       shared_l2_weights.scalar_type() == torch::kFloat8_e4m3fn);
        const auto shared_intermediate_hidden = static_cast<int>(shared_l2_weights.size(1));
        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;
        DG_HOST_ASSERT(shared_l1_weights.size(0) == shared_intermediate_hidden * 2 and shared_l1_weights.size(1) == hidden);
        DG_HOST_ASSERT(shared_l2_weights.size(0) == hidden);
        for (const auto& [sf, mn, k]: {std::make_tuple(shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden),
                                       std::make_tuple(shared_l2_weights_sf, hidden, shared_intermediate_hidden)}) {
            DG_HOST_ASSERT(sf.scalar_type() == torch::kInt and sf.dim() == 2);
            DG_HOST_ASSERT(sf.size(0) == mn and sf.size(1) == k / 128);
            DG_HOST_ASSERT(sf.stride(0) == 1 and sf.stride(1) >= mn);
        }
    }

    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_experts == num_experts_per_rank * num_ranks);
    const auto [num_required_bytes, slice] = get_symm_buffer_size_for_nvfp4_mega_moe_inference(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden, num_shared_experts);
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));
    const auto [x, x_sf, x_scales, topk_idx, topk_weights, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf,
                shared_x, shared_x_sf, shared_l2_acts, shared_l2_acts_sf] = slice(sym_buffer);

    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    sm100_nvfp4_mega_moe_inference(
        y, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf,
        l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
        l1_alphas, l2_alphas, l2_act_scales,
        num_shared_experts,
        shared_x, shared_x_sf, shared_l2_acts, shared_l2_acts_sf,
        shared_l1_weights, shared_l2_weights, shared_l1_weights_sf, shared_l2_weights_sf,
        locality_domain::get_balanced_sm_locality_domains(),
        cumulative_local_expert_recv_stats,
        sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank,
        num_experts_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        activation_clamp, fast_math);

    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        sym_buffer.zero_();
}

// ---- end NVFP4 ----
