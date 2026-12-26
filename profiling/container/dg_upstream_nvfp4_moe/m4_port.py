"""Wide L2 readiness masks for upstream DeepGEMM 09e7d8e's Mega MoE inference kernel.

Upstream keeps one 64-bit readiness word per ring block (one bit per FC1 N block), so
2 * intermediate / 128 <= 64, i.e. intermediate <= 4096. MiniMax-M4 has 5120 (80 blocks).
Same change as the stock profiler image's wide-readiness patch on 1fc9c66
(DeepInfer DeepGEMM wide-readiness patch): ceil(blocks / 64) words per ring block; one word,
and the same code, at every shape that compiled before.

Source slots: upstream reserves a fixed 512 * 65536 combine source slots (one per expert,
source rank and token per GPU) inside MegaMoESignals and asserts num_experts * tokens per GPU
fits it, i.e. T <= 87381 at 384 experts. The reservation is a size, not an algorithmic bound
(offsets are (expert * num_ranks + rank) * T + token). The port keeps the fixed region and its
position, and extends it past the struct end by the shape's excess (zeroed with the buffer),
moving the combine metadata after it. Every shape within the reservation keeps upstream's
layout byte for byte.

Usage: python3 m4_port.py <DeepGEMM 09e7d8e checkout>
"""
import sys
from pathlib import Path

inc = Path(sys.argv[1]) / "deep_gemm/include/deep_gemm"


def sub(path, old, new, count=1):
    text = path.read_text()
    n = text.count(old)
    if n != count:
        raise SystemExit(f"{path.name}: expected {count} match(es), found {n}:\n{old}")
    path.write_text(text.replace(old, new))


sched = inc / "scheduler/mega_moe/inference.cuh"
sub(sched,
    """    static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    DG_STATIC_ASSERT(kNumL1BlockNs <= 64, "Too many L1 N blocks for the L2 readiness mask");
""",
    """    // m4 port: ceil(kNumL1BlockNs / 64) mask words per ring block (one word up to 64 blocks, as before)
    static constexpr uint32_t kNumWords = (kNumL1BlockNs + 63) / 64;
    static constexpr uint64_t kFullMask = kNumL1BlockNs >= 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    DG_STATIC_ASSERT(kNumL1BlockNsPerL2KBlock > 0 and kNumL1BlockNsPerL2KBlock < 64 and
                     64 % kNumL1BlockNsPerL2KBlock == 0, "An L2 K block must fit in one mask word");
""")
sub(sched,
    """    CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
    }
""",
    """    CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        if constexpr (kNumWords == 1)
            ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
        else
            ptx::red_xor_rel(mask_ptr + n_block_idx / 64, 1ull << (n_block_idx % 64));
    }
""")
sub(sched,
    """    CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << (k_block_idx * kNumL1BlockNsPerL2KBlock);
        if (pending_mask & k_block_mask) {
            do {
                pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;
""",
    """    CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
        const uint64_t* word_ptr = mask_ptr;
        uint32_t first_bit = k_block_idx * kNumL1BlockNsPerL2KBlock;
        if constexpr (kNumWords > 1) {
            // K blocks are consumed in increasing order: entering a new word drops the previous word's snapshot
            word_ptr += first_bit / 64;
            first_bit %= 64;
            if (first_bit == 0)
                pending_mask = ~0ull;
        }
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << first_bit;
        if (pending_mask & k_block_mask) {
            do {
                pending_mask = ptx::ld_acq_gpu(word_ptr) ^ expected_mask;
""")

for name in ("sm100_fp8_fp4_mega_moe_inference.cuh", "sm100_bf16_mega_moe_inference.cuh"):
    k = inc / "impls" / name
    sub(k,
        "    using L2KBlockDependency = mega_moe::inference::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;\n",
        "    using L2KBlockDependency = mega_moe::inference::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;\n"
        "    constexpr uint32_t kMaskWords = L2KBlockDependency::kNumWords;  // m4 port\n"
        "    DG_STATIC_ASSERT(kNumRingBlocks <= layout::inference::MegaMoESignals::kNumMaxRingBlocks / kMaskWords,\n"
        "                     \"m4 port: ring readiness masks exceed the reserved workspace\");\n")
    sub(k,
        "                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;\n",
        "                    #pragma unroll\n"
        "                    for (uint32_t w = 0; w < kMaskWords; ++ w)\n"
        "                        *workspace.get_l2_full_mask_ptr(((expert_pool_block_offset + j) % kNumRingBlocks) * kMaskWords + w) = 0;\n")
    sub(k,
        "L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);",
        "L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx * kMaskWords), pool_block_idx / kNumRingBlocks);")
    sub(k,
        "L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);",
        "L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx * kMaskWords), n_block_idx);")
layout = inc / "layout/mega_moe_inference.cuh"
sub(layout,
    """    alignas(128) uint32_t source_token_topk_idx[kNumMaxSourceSlots];
};
""",
    """    alignas(128) uint32_t source_token_topk_idx[kNumMaxSourceSlots];
};
// m4 port: source slots past kNumMaxSourceSlots continue right after the struct
DG_STATIC_ASSERT(offsetof(MegaMoESignals, source_token_topk_idx) + sizeof(uint32_t) * MegaMoESignals::kNumMaxSourceSlots
                 == sizeof(MegaMoESignals), "m4 port: source slots must end the signal struct");
""")
sub(layout,
    "        DG_UNIFIED_ASSERT(static_cast<uint64_t>(num_experts) * num_max_tokens_per_rank <= MegaMoESignals::kNumMaxSourceSlots);\n",
    "        // m4 port: slots past the fixed reservation extend it (get_num_extra_source_slots); offsets stay 32-bit\n"
    "        DG_UNIFIED_ASSERT(static_cast<uint64_t>(num_experts) * num_max_tokens_per_rank <= 0xffffffffull);\n")
sub(layout,
    """        // Fixed-position global and expert signals
        num_bytes += sizeof(MegaMoESignals);
""",
    """        // Fixed-position global and expert signals
        num_bytes += sizeof(MegaMoESignals);
        num_bytes += get_num_extra_source_slots() * sizeof(uint32_t);  // m4 port
""")
sub(layout,
    """    CUTLASS_HOST_DEVICE
    uint64_t get_num_bytes() const {
        uint64_t num_bytes = 0;

        // Fixed-position global and expert signals""",
    """    // m4 port: source slots this shape needs beyond the fixed reservation
    CUTLASS_HOST_DEVICE
    uint64_t get_num_extra_source_slots() const {
        const auto num_slots = static_cast<uint64_t>(num_experts) * num_max_tokens_per_rank;
        return num_slots > MegaMoESignals::kNumMaxSourceSlots ? num_slots - MegaMoESignals::kNumMaxSourceSlots : 0;
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_num_bytes() const {
        uint64_t num_bytes = 0;

        // Fixed-position global and expert signals""")
sub(layout,
    "        const auto base = math::advance_ptr<TokenSrcMetadata>(signals, sizeof(MegaMoESignals));\n",
    "        const auto base = math::advance_ptr<TokenSrcMetadata>(\n"
    "            signals, sizeof(MegaMoESignals) + get_num_extra_source_slots() * sizeof(uint32_t));  // m4 port\n")
print("m4 port applied to", inc)
