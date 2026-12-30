"""Derive a Qwen3-Coder-480B expert popularity BORROWED from the Qwen3-235B-A22B-Thinking-2507-FP8 capture.

No capture of Qwen3-Coder-480B exists, and none of a model with its 160 experts. The capture comes from the same model family (128
experts, top-8, 94 MoE layers) but its expert and layer counts differ, so both axes are resampled at the same relative position:
  1. layer l of 62 takes capture layer l*94//62;
  2. expert e of 160 takes the count of capture expert e*128//160, so every fourth expert's load appears twice. Each load relative to
     the mean stays close to the capture's;
  3. counts are multiplied by top_k, so every layer's total divides by it.
That the skew carries over to 160 experts is a guess.

Usage: python3 model/expert_popularity/derive_borrowed_qwen3_coder.py <capture popularity.json> <out.json>
"""
import json
import sys
from pathlib import Path

SOURCE = ("hf://datasets/UW-SyFI/servingstudio-workload@c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/"
          "qwen3_235b_thinking_fp8/vllm/ctx8k_out1k/capture/20260803/popularity.json")
LAYERS, EXPERTS, TOP_K, EP_SIZE = 62, 160, 8, 8


def shares(counts):
    total = sum(counts)
    return [count / total for count in counts]


capture = json.loads(Path(sys.argv[1]).read_text())
source = capture["counts_by_layer"]
layers, experts = len(source), len(source[0])
counts = [[TOP_K * source[layer * layers // LAYERS][expert * experts // EXPERTS] for expert in range(EXPERTS)] for layer in range(LAYERS)]
all_layers = [sum(column) for column in zip(*counts)]
Path(sys.argv[2]).write_text(json.dumps({
    "schema_version": 2,
    "model": f"Qwen3-Coder-480B BORROWED from Qwen3-235B-A22B-Thinking-2507-FP8 routing, 128 experts resampled to 160 ({SOURCE}; "
             "see derive_borrowed_qwen3_coder.py)",
    "num_moe_layers": LAYERS,
    "num_logical_experts": EXPERTS,
    "expert_parallel_size": EP_SIZE,
    "experts_per_rank": EXPERTS // EP_SIZE,
    "experts_per_token": TOP_K,
    "count_semantics": "logical_routed_token_assignments",
    "aggregation": {"scope": "all_captured_eplb_steps", "observed_eplb_step_min": 0, "observed_eplb_step_max": 0,
                    "record_count": capture["record_count"]},
    "expert_partitioning": {"kind": "contiguous_logical_expert_ids", "layout": "rank_major"},
    "counts_by_layer": counts,
    "probabilities_by_layer": [shares(layer) for layer in counts],
    "counts_all_layers": all_layers,
    "probabilities_all_layers": shares(all_layers),
}) + "\n")
