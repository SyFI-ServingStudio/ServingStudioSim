"""Derive a MiniMax-M4 expert-popularity marginal BORROWED from a DeepSeek-V4.1-Flash
token corpus (no M4 routing capture exists).

Source: UW-SyFI/servingstudio-workload @ 9c64b393b4d5769ffb88d5d74a1f67f6985dea4f,
deepseek_v41_flash/vllm_dspark_k5/diverse_100/capture/20261106 (target routes of a
vLLM DSpark k5 serving run, verify tokens included; 135,144 tokens x 40 MoE layers x top-6
over 384 experts).  The source is read, never modified.

Transformation (all choices recorded in the sidecar <out>.provenance.json):
  1. counts_by_layer[l][e] = number of tokens whose top-6 at DSV4.1 layer l contains e.
  2. Layer axis 40 -> 64 by relative depth: M4 MoE layer j takes DSV4.1 layer floor(j*40/64).
  3. Expert ids map 1:1 (both 384 logical experts, contiguous rank-major ids).
  4. top-6 -> top-4: per-expert assignment SHARES are kept; counts are multiplied by 2 so
     every layer total (6T -> 12T) is divisible by top_k=4. Feasibility (4c <= total) holds
     because c <= T.
Usage: python3 model/expert_popularity/derive_borrowed_popularity.py <capture_dir> <out.json>
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

SRC_REPO = "UW-SyFI/servingstudio-workload"
SRC_REV = "9c64b393b4d5769ffb88d5d74a1f67f6985dea4f"
SRC_PATH = "deepseek_v41_flash/vllm_dspark_k5/diverse_100/capture/20261106"
M4_MOE_LAYERS, M4_TOPK, SCALE = 64, 4, 2

cap, out = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((cap / "manifest.json").read_text())
T, L, E, K = man["num_tokens"], man["num_layers"], man["num_experts"], man["top_k"]
raw = (cap / man["data_file"]).read_bytes()
fnv = 0xcbf29ce484222325
ids = np.frombuffer(raw, dtype="<u2").reshape(T, L, K)
assert ids.max() < E
src = np.zeros((L, E), dtype=np.int64)
for l in range(L):
    src[l] = np.bincount(ids[:, l, :].ravel(), minlength=E)
    assert src[l].sum() == T * K and src[l].max() <= T
layer_map = [j * L // M4_MOE_LAYERS for j in range(M4_MOE_LAYERS)]
counts = [[int(SCALE * c) for c in src[s]] for s in layer_map]
def probs(v):
    t = sum(v); return [c / t for c in v]
all_counts = [sum(col) for col in zip(*counts)]
prof = {
    "schema_version": 2,
    "model": f"MiniMax-M4 BORROWED from deepseek-ai/DeepSeek-V4.1-Flash-1017 routing "
             f"(hf://datasets/{SRC_REPO}@{SRC_REV}/{SRC_PATH}; see .provenance.json)",
    "num_moe_layers": M4_MOE_LAYERS,
    "num_logical_experts": E,
    "expert_parallel_size": 4,
    "experts_per_rank": E // 4,
    "experts_per_token": M4_TOPK,
    "count_semantics": "logical_routed_token_assignments",
    "aggregation": {"scope": "all_captured_eplb_steps", "observed_eplb_step_min": 0,
                    "observed_eplb_step_max": 0, "record_count": T},
    "expert_partitioning": {"kind": "contiguous_logical_expert_ids", "layout": "rank_major"},
    "counts_by_layer": counts,
    "probabilities_by_layer": [probs(v) for v in counts],
    "counts_all_layers": all_counts,
    "probabilities_all_layers": probs(all_counts),
}
out.write_text(json.dumps(prof))
# imbalance summary per source layer at EP8 (48 experts/rank): max rank share / mean
def ep_ratio(v, ep):
    r = np.asarray(v).reshape(ep, -1).sum(1); return float(r.max() / r.mean())
summary = {
    "per_layer_max_over_mean_expert_load": [float(src[l].max() / src[l].mean()) for l in range(L)],
    "per_layer_busiest_rank_over_mean_ep8_id_contiguous": [ep_ratio(src[l], 8) for l in range(L)],
    "all_layers_max_over_mean_expert_load": float(src.sum(0).max() / src.sum(0).mean()),
}
prov = {
    "borrowed": True,
    "target_model": "MiniMax-M4 (no routing capture exists)",
    "source": {"repo": SRC_REPO, "revision": SRC_REV, "path": SRC_PATH,
               "manifest": man, "routes_sha256": hashlib.sha256(raw).hexdigest(),
               "checkpoint": "deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170",
               "engine": "vLLM DSpark k5, TP4 EP4, diverse_100 enwik9, concurrency 64, B200"},
    "why_this_source": "closest real model: 384 routed experts + 1 shared, noaux_tc, MegaMoE kernel family; "
                       "DSpark capture preferred over the non-spec 20260924 one because M4 verifies DSpark blocks "
                       "and this corpus includes the target's routing of verify (draft) positions",
    "transformation": {
        "marginal": "counts_by_layer[l][e] = tokens whose top-6 at source layer l includes expert e",
        "layer_map_m4_to_source": layer_map,
        "layer_map_rule": "relative depth: j*40//64",
        "expert_map": "identity (384 -> 384)",
        "top_k": "source top-6 -> M4 top-4: assignment shares kept; counts x2 so totals divide by 4",
        "aggregation_metadata": "v2 scope required by the loader; eplb steps 0/0 (corpus has none), record_count = source tokens",
    },
    "derived_file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    "summary": summary,
    "script": "tools/m4-routing/derive_borrowed_popularity.py",
}
Path(str(out) + ".provenance.json").write_text(json.dumps(prov, indent=1))
print(json.dumps(summary["all_layers_max_over_mean_expert_load"]),
      "ep8 busiest/mean per layer (min/med/max):",
      np.min(summary["per_layer_busiest_rank_over_mean_ep8_id_contiguous"]),
      np.median(summary["per_layer_busiest_rank_over_mean_ep8_id_contiguous"]),
      np.max(summary["per_layer_busiest_rank_over_mean_ep8_id_contiguous"]),
      "expert max/mean per layer med:", np.median(summary["per_layer_max_over_mean_expert_load"]))
