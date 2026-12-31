"""Loads of the DeepSeek-V4.1 DSpark draft's experts, BORROWED from the target's own routing: no capture records the draft's routes.

Draft layer s takes target layer 37 + s, the layer whose hidden states it reads. The target routes top-6 of 384 experts and the draft top-3
of 128, so every third expert (OFFSET, OFFSET + 3, ...) stands for one of the draft's, in the same order: each of the four ranks keeps a
third of its experts. Shares among the kept experts are unchanged. Which third to keep is a free choice; OFFSET 0 is the file in this
directory, and 1 and 2 show how much it matters.

Usage: python3 model/expert_popularity/derive_borrowed_dsv41_draft.py <capture_dir> <out.json> [offset]
capture_dir holds manifest.json and routes.u16 of SRC_PATH in the public dataset SRC_REPO.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SRC_REPO = "UW-SyFI/servingstudio-workload"
SRC_REV = "9c64b393b4d5769ffb88d5d74a1f67f6985dea4f"
SRC_PATH = "deepseek_v41_flash/vllm_dspark_k5/diverse_100/capture/20261106"
SOURCE_LAYERS = [37, 38, 39]
DRAFT_EXPERTS, DRAFT_TOPK, EP_SIZE = 128, 3, 4


def shares(counts: list[int]) -> list[float]:
    total = sum(counts)
    return [count / total for count in counts]


def main() -> None:
    capture, out = Path(sys.argv[1]), Path(sys.argv[2])
    offset = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    manifest = json.loads((capture / "manifest.json").read_text())
    tokens, experts = manifest["num_tokens"], manifest["num_experts"]
    stride = experts // DRAFT_EXPERTS
    assert experts == stride * DRAFT_EXPERTS and 0 <= offset < stride
    raw = (capture / manifest["data_file"]).read_bytes()
    routes = np.frombuffer(raw, dtype="<u2").reshape(tokens, manifest["num_layers"], manifest["top_k"])
    # Times DRAFT_TOPK, so that a layer's total is a whole number of tokens.
    counts = [
        [int(count) * DRAFT_TOPK for count in np.bincount(routes[:, layer].ravel(), minlength=experts)[offset::stride]]
        for layer in SOURCE_LAYERS
    ]
    # A token takes an expert at most once.
    assert all(max(layer) * DRAFT_TOPK <= sum(layer) for layer in counts)
    every_layer = [sum(column) for column in zip(*counts)]
    source = f"hf://datasets/{SRC_REPO}@{SRC_REV}/{SRC_PATH}"
    profile = {
        "schema_version": 2,
        "model": f"DeepSeek-V4.1-Flash DSpark draft, BORROWED from target layers {SOURCE_LAYERS}, experts {offset}, {offset + stride}, ... ({source})",
        "num_moe_layers": len(SOURCE_LAYERS),
        "num_logical_experts": DRAFT_EXPERTS,
        "expert_parallel_size": EP_SIZE,
        "experts_per_rank": DRAFT_EXPERTS // EP_SIZE,
        "experts_per_token": DRAFT_TOPK,
        "count_semantics": "logical_routed_token_assignments",
        "aggregation": {"scope": "all_captured_eplb_steps", "observed_eplb_step_min": 0, "observed_eplb_step_max": 0, "record_count": tokens},
        "expert_partitioning": {"kind": "contiguous_logical_expert_ids", "layout": "rank_major"},
        "counts_by_layer": counts,
        "probabilities_by_layer": [shares(layer) for layer in counts],
        "counts_all_layers": every_layer,
        "probabilities_all_layers": shares(every_layer),
    }
    out.write_text(json.dumps(profile))

    def rank_imbalance(layer: list[int]) -> float:
        ranks = np.asarray(layer).reshape(EP_SIZE, -1).sum(1)
        return round(float(ranks.max() / ranks.mean()), 4)

    provenance = {
        "borrowed": True,
        "stands_for": "the DSpark draft's three MoE layers; no capture of them exists",
        "source": {"dataset": source, "manifest": manifest, "routes_sha256": hashlib.sha256(raw).hexdigest()},
        "source_layer_of_each_draft_layer": SOURCE_LAYERS,
        "expert_map": f"draft expert e = target expert {stride}e + {offset}",
        "busiest_rank_over_mean": [rank_imbalance(layer) for layer in counts],
        "busiest_expert_over_mean": [round(max(layer) * DRAFT_EXPERTS / sum(layer), 4) for layer in counts],
        "script": "model/expert_popularity/derive_borrowed_dsv41_draft.py",
        "derived_file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    Path(f"{out}.provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(json.dumps({key: provenance[key] for key in ("expert_map", "busiest_rank_over_mean", "busiest_expert_over_mean")}))


if __name__ == "__main__":
    main()
