"""Summarize full-target timing-predict rows and their critical-path kernel times."""
import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path

import pyarrow.parquet as pq

from tools.m4.cp_prefill_predict import LENGTHS, ROOT


def component(slot):
    name = slot["name"]
    if "prefix_broadcast" in name:
        return "prefix_broadcast"
    if ".attn." in name:
        if name.endswith((".q_to_rows", ".o_to_heads", ".new_kv_all_gather")):
            return name.split(".")[-1]
        if name.endswith((".fused_ag", ".fused_rs")):
            return "fused_projection_and_comm"
        if name.endswith((".ag", ".rs")):
            return "hidden_ag_rs"
        if ".indexer." in name:
            return "indexer"
        if name.endswith(".attn_prefill"):
            return "attention"
        if slot["kind"] == "single_gemm":
            return "q_kv_o_gemms"
        return "attention_glue_norm"
    if ".moe." in name:
        return "moe"
    if ".mlp." in name:
        return "dense_mlp"
    return "embedding_output"


def ledger(section, row):
    totals = []
    values = row["slot_time_ms"]
    flags = row["slot_coverage"]
    slots = section["slots"]
    # Flat nodes store the contiguous indices of their direct children.
    for node in reversed(section["nodes"]):
        kind, config = next(iter(node.items()))
        if kind == "Leaf":
            name = component(slots[config])
            value = values[config]
            if flags[config] & 4:
                raise ValueError(f"Missing timing coverage for {slots[config]['name']}")
            totals.append(Counter({name: value}))
            continue
        span = config["children"]
        n = len(section["nodes"])
        children = [totals[n - 1 - i] for i in range(span["start"], span["end"])]
        if kind in ("Max", "Parallel"):
            critical = max(children, key=lambda d: sum(d.values()))
            costs = Counter({k: v / config["overlap"] for k, v in critical.items()})
        elif kind in ("Sum", "Scale"):
            costs = Counter()
            for child in children:
                costs.update(child)
            if kind == "Scale":
                costs = Counter({k: v * config["n"] for k, v in costs.items()})
        else:
            raise ValueError(kind)
        totals.append(costs)
    costs = totals[-1]
    if not isclose(costs.total(), row["total_time_ms"], rel_tol=2e-6, abs_tol=2e-5):
        raise ValueError(f"Ledger {costs.total()} disagrees with simulation {row['total_time_ms']}")
    return costs


def emit(path, rows):
    if not rows:
        return
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(keys), restval=0, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(gpu, budget, widths):
    summaries = []
    ledgers = []
    coverage = set()
    for width in widths:
        layout = f"cp-g{width}" if width else "tp8"
        name = f"{gpu}-{layout}-c{budget}"
        raw = ROOT / "timing" / name / "raw"
        manifest = json.loads((raw / "cost_manifest/worker_predict_0.json").read_text())
        sections = {s["section"]: s for s in manifest["sections"]}
        inputs = json.loads((ROOT / "configs" / f"{name}-inputs.json").read_text())
        rows = pq.read_table(raw / "cost_log/worker_predict_0.parquet").to_pylist()
        cumulative = 0.
        for meta, row in zip(inputs, rows, strict=True):
            section = sections[row["section"]]
            costs = ledger(section, row)
            for slot, flag, ms in zip(section["slots"], row["slot_coverage"], row["slot_time_ms"], strict=True):
                if ms and flag:
                    coverage.add((layout, meta["mode"], slot["kind"], flag))
            total = row["total_time_ms"]
            ledgers.append({"layout": layout, **meta, "total_ms": total, **costs})
            if meta["mode"] == "lone":
                cumulative += total
                end = meta["prefix"] + meta["rows"]
                if end in LENGTHS:
                    summaries.append({"layout": layout, "mode": "lone", "tokens": end,
                                      "metric": "ttft_seconds", "value": cumulative / 1000})
            else:
                rate = meta["mode"].startswith("loaded_")
                summaries.append({"layout": layout, "mode": meta["mode"], "tokens": meta["prefix"],
                                  "metric": "tokens_per_second" if rate else "step_ms",
                                  "value": budget * 1000 / total if rate else total})
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    label = f"{gpu}-c{budget}"
    emit(out / f"{label}-coverage.csv", [
        dict(layout=layout, mode=mode, kind=kind, flags=flag)
        for layout, mode, kind, flag in sorted(coverage)])
    emit(out / f"{label}-ledger.csv", ledgers)
    emit(out / f"{label}-summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="B200")
    parser.add_argument("--chunk", required=True, type=int)
    parser.add_argument("--width", nargs="+", type=int, default=[0, 1, 2, 4, 8])
    args = parser.parse_args()
    summarize(args.gpu, args.chunk, args.width)
