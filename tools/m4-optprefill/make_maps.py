"""Write one semantic location map per (arch_type, exact non-communication location set) found in
the rerun manifests, using the m4-work rules (gen_maps_m4work.py, by location name only) plus the
indexer round-2 leaves the step-1 runtimes now compile:
  indexer.prefill_fused  (fused_block_indexer_prefill) -> []  (alternate path; the FP4 prefill
                          logits row stays on indexer.logits, like decode_fused vs decode_logits)
  indexer.decode_stream  (fused_block_indexer_decode)  -> []
CP runs (prefill-only pool, no decode leaves) use the m4-work 'cp' variant. Output goes to
wt-m4-optprefill/model/work/location_maps/minimax_m4_step1_<dep>_idx.json.

usage: make_maps.py <runs root>
"""
import glob, json, sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import gen_maps_m4work as g

COMM = {"all_reduce", "all_reduce_fusion", "all_reduce_residual_rms_norm", "all_gather", "reduce_scatter",
        "all_to_all", "moe_alltoall", "moe_ep_all_gather", "moe_ep_quantized_all_gather", "row_all_gather",
        "fixed_collective", "moe_ep_reduce_scatter", "broadcast", "gather", "scatter", "send", "recv",
        "sparse_mla_shard_q"}
OUT = Path("/raid/kanzhu/ServingStudio/wt-m4-optprefill/model/work/location_maps")
_attn = g.attn_rule


def attn_rule(t, leaf, variant):
    if leaf in ("indexer.prefill_fused", "indexer.decode_stream"):
        return []
    return _attn(t, leaf, variant)


g.attn_rule = attn_rule


def main():
    seen = {}
    for run in sorted(glob.glob(sys.argv[1] + "/*/*/success")):
        run = Path(run).parent
        cfg = yaml.safe_load((run / "preset.yaml").read_text())
        (pool,) = cfg["pools"].values()
        arch = pool["groups"][0]["arch"]["type"]
        locs = []
        for p in sorted((run / "raw/cost_manifest").glob("*.json")):
            for s in json.load(open(p))["sections"]:
                for x in s["slots"]:
                    if x["kind"] not in COMM and not x["kind"].startswith(("p2p", "nccl", "comm")) and x["name"] not in locs:
                        locs.append(x["name"])
        key = (arch, tuple(sorted(locs)))
        seen.setdefault(key, []).append(run.name)
    for i, ((arch, locs), runs) in enumerate(sorted(seen.items())):
        variant = "cp" if "cp_prefill" in arch else "unified"
        dep = arch.replace("minimax_m4_", "").replace("_ep_moe_dspark", "").replace("_ep_moe", "")
        mid = f"minimax-m4-step1-{dep}-idx-v1" + ("" if i == 0 or True else "")
        name = f"minimax_m4_step1_{dep}_idx"
        # Disambiguate when one arch has several location sets.
        same = [k for k in seen if k[0] == arch]
        if len(same) > 1:
            j = sorted(same).index((arch, locs))
            mid += f"-{j}"; name += f"_{j}"
        doc = {"schema_version": 1, "mapping_id": mid, "arch_types": [arch],
               "locations": [{"location": n, "semantics": g.rule(n, variant)} for n in locs]}
        (OUT / f"{name}.json").write_text(json.dumps(doc, indent=2) + "\n")
        print(name, arch, len(locs), "runs:", runs)


if __name__ == "__main__":
    main()
