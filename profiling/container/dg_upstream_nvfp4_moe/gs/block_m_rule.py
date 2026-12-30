"""BLOCK_M rule of deepgemm_sm100_upstream_nvfp4_gs, applied to the image's DeepGEMM tree (/opt/dg-upstream/DeepGEMM,
already m4_port.py + nvfp4_port.py patched) before _C is rebuilt.

The NVFP4 host launch (csrc/jit_kernels/impls/sm100_nvfp4_mega_moe_inference.hpp) took BLOCK_M from the FP8 path's
heuristic, get_block_config_for_mega_moe_inference(..., MXFP8FP4). This patch gives it its own function,
get_block_m_for_nvfp4_mega_moe_inference (rule below), and registers it in _C under the same name, so the runner
(which needs BLOCK_M for the shared expert's SF layout) asks the very function the launch uses. The FP8/BF16 paths
and get_block_m_for_mega_moe_inference are unchanged.

usage: python3 block_m_rule.py <DeepGEMM tree>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])

RULE = r"""
// deepgemm_sm100_upstream_nvfp4_gs BLOCK_M (profiling/container/dg_upstream_nvfp4_moe/gs/block_m_rule.py).
//   @RULE_DOC@
static int get_block_m_for_nvfp4_mega_moe_inference(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& num_shared_experts) {
    DG_HOST_ASSERT(num_tokens >= 0 and num_ranks > 0 and num_experts % num_ranks == 0);
@RULE_BODY@
}

static std::tuple<int, int, int, int, int> get_block_config_for_nvfp4_mega_moe_inference(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens, const int& num_shared_experts) {
    const int block_m = get_block_m_for_nvfp4_mega_moe_inference(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, num_shared_experts);
    DG_HOST_ASSERT(std::any_of(
        layout::inference::kCandidateBlockM, layout::inference::kCandidateBlockM + layout::inference::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; }));
    // Upstream's STORE_BLOCK_M, BLOCK_K (128 B) and thread layout for the chosen BLOCK_M
    const int store_block_m = block_m <= 16 ? 8 : block_m <= 64 ? 16 : block_m <= 192 ? 32 : 40;
    return {2, block_m, store_block_m, 128, 2 * 128};
}

static void sm100_nvfp4_mega_moe_inference("""

RULE_DOC = """BLOCK_M = the smallest candidate >= n_cap = min(4 * lambda, num_tokens * num_ranks), or 240 when n_cap > 192.
//   lambda = num_tokens * num_ranks * num_topk / num_experts is the mean rows per local expert; no expert can get more
//   than num_tokens * num_ranks rows. Mechanism: each M block of an expert streams that expert's full weight tiles
//   (40 L1 + 28 L2 cluster tasks of 256 x K NVFP4), so the M-block count drives the time, and the host does not
//   know the routing. ceil(n / 240) <= ceil(n / b) for every n and b: 240 gives the fewest routed and shared
//   (ceil(num_tokens / BLOCK_M)) blocks for any routing, at the cost of MMA padding (UMMA_N = BLOCK_M), which only
//   shows when an expert's rows are far below the tile. A smaller tile is chosen only when it still holds 4x the
//   mean rows in one block, i.e. lambda <= 48; the margin 4 minimizes the worst loss vs the best tile over skewed
//   and balanced routings in the sweep (busiest local expert up to 2.7x the mean at r64, 11x at e384).
//   Set from the B300 forced-BM sweep (minimax-m4 archive: experiments/m4_decode/nvfp4_moe/versions/gs_bm_rule/REPORT.md)."""
RULE_BODY = '''    const double num_mean_rows = static_cast<double>(num_tokens) * num_ranks * num_topk / num_experts;
    const double num_capped_rows = std::min(4.0 * num_mean_rows, static_cast<double>(num_tokens) * num_ranks);
    for (const int& candidate: layout::inference::kCandidateBlockM) {
        if (candidate >= num_capped_rows)
            return candidate;
    }
    return layout::inference::kMaxCandidateBlockM;'''


def sub(path, old, new, count=1):
    text = path.read_text()
    n = text.count(old)
    if n != count:
        raise SystemExit(f"{path.name}: expected {count} match(es), found {n}:\n{old}")
    path.write_text(text.replace(old, new))


host = root / "csrc/jit_kernels/impls/sm100_nvfp4_mega_moe_inference.hpp"
sub(host, "\nstatic void sm100_nvfp4_mega_moe_inference(",
    RULE.replace("@RULE_DOC@", RULE_DOC).replace("@RULE_BODY@", RULE_BODY))
sub(host, """    // Tiling: the FP8 heuristic's BLOCK_M choice (same token counts per expert), BLOCK_K = 256 elements
    const auto [cluster_size, block_m, store_block_m, block_k_fp8, num_epilogue_threads] =
        get_block_config_for_mega_moe_inference(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens,
                                                 MmaKind::MXFP8FP4);""",
    """    // Tiling: this backend's own BLOCK_M rule (get_block_m_for_nvfp4_mega_moe_inference), BLOCK_K = 256 elements
    const auto [cluster_size, block_m, store_block_m, block_k_fp8, num_epilogue_threads] =
        get_block_config_for_nvfp4_mega_moe_inference(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                                      num_tokens, num_shared_experts);""")
api = root / "csrc/apis/mega_moe_inference.hpp"
sub(api, '    m.def("nvfp4_mega_moe_inference", &nvfp4_mega_moe_inference);\n',
    '    m.def("nvfp4_mega_moe_inference", &nvfp4_mega_moe_inference);\n'
    '    m.def("get_block_m_for_nvfp4_mega_moe_inference", &get_block_m_for_nvfp4_mega_moe_inference);\n')
print("nvfp4 gs block_m rule applied")
