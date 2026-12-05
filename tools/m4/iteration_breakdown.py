"""Read Analyzer's per-case critical-path leaves and reconcile them with each total."""
import argparse
import csv
import json
from pathlib import Path
import sys

COLUMNS = ("MoE", "attention", "indexer", "comm", "other")
DRAFT_ATTENTION = {
    "input_norm", "context_kv", "context_kv_store", "qkv_proj", "qk_norm_rope",
    "attention", "o_proj",
}
COLLECTIVES = {"fixed_collective", "row_all_gather", "moe_ep_reduce_scatter", "all_reduce", "all_reduce_fusion"}


def category(slot):
    name, kind = slot["name"], slot["kind"]
    if ".indexer." in name:
        return "indexer"
    if ".moe_layers.moe." in name:
        return "MoE"
    if kind in COLLECTIVES or name.endswith((".batch_sharded_all_to_all", ".batch_sharded_gather")):
        return "comm"
    if ".attn." in name or (
        ".draft.layers." in name and name.rsplit(".", 1)[-1] in DRAFT_ATTENTION
    ):
        return "attention"
    return "other"


def rows(directory):
    manifest = json.loads((directory / "raw/cost_manifest/worker_predict_0.json").read_text())
    slots = next(s["slots"] for s in manifest["sections"] if s["section"] == "iter")
    breakdown = json.loads((directory / "payloads/iter_breakdown.json").read_text())
    if breakdown["omitted"]:
        raise ValueError(f"{directory}: incomplete Analyzer report")
    for case in breakdown["iterations"]:
        ms = dict.fromkeys(COLUMNS, 0.0)
        for node in case["nodes"]:
            if node["kind"] == "leaf":
                ms[category(slots[node["slot"]])] += node["total_ms"]
        # Analyzer serializes node values to ns; its root time comes from f32.
        if abs(sum(ms.values()) - case["total_ms"]) > 0.005:
            raise ValueError(f"{directory}: leaf times do not reconcile on iteration {case['iter_id']}")
        yield [directory.name, case["iter_id"], case["total_ms"], *(ms[k] for k in COLUMNS)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    writer = csv.writer(sys.stdout)
    writer.writerow(["run", "case", "total_ms", *COLUMNS])
    for directory in parser.parse_args().directories:
        writer.writerows(rows(directory))
