"""Reduce completed run reports. Full-scope times and sampled bound classes stay distinct."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from analyze_runs import OUT, WORK

RUNGS = ("R0", "R1", "R2", "R3", "R4a", "R4b", "R5")
FIELDS = (
    "real",
    "busy",
    "balanced",
    "per_config_best",
    "sustained_limit",
    "achievable_limit",
    "hardware_limit",
)
GAPS = ("idle", "imbalance", "config_gap", "kernel_gap", "power_gap", "hardware_gap")


def load(p):
    return json.loads(p.read_text())


def save(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def block(k, name):
    if ".draft." in name or ".aux_gather." in name:
        return "draft"
    if ".moe." in name or k in ("mega_gate", "mega_moe"):
        return "MoE"
    if k == "fused_block_indexer_decode":
        return "index logits + select"
    if k in ("mqa_logits_prefill_chunk", "dsa_paged_mqa_logits_decode"):
        return "index logits"
    if k in ("candidate_block_max", "deep_select_topk"):
        return "index select"
    if k == "sparse_shared_kv_mqa_attention":
        return "MSA2 attention"
    if ".indexer." in name:
        return "indexer / other"
    if "gemm" in k:
        return "GEMM"
    if any(x in k for x in ("collective", "gather", "scatter", "all_reduce", "all_to_all")):
        return "comm"
    return "KV / norm / other"


def reduce():
    runs, kinds, sources = [], [], []
    for log in sorted(WORK.glob("*/timing.json")):
        meta = load(log)
        src = Path(meta["source"])
        dest = Path(meta["snapshot"])
        root = Path(meta["limits"])
        rid = log.parent.name
        stage = rid.split("_")[0]
        unit = "GPU·s/1M prefill tokens" if stage == "prefill" else "GPU·ms/output token"
        tokens = load(dest / "summary.json")[
            "prefill_tokens" if stage == "prefill" else "decode_tokens"
        ]
        scale = (1e6 if stage == "prefill" else 1000) / tokens
        classes = defaultdict(set)
        missing_work = Counter()
        active = Counter()
        manifests = {}
        for p in (root / "raw/cost_manifest").glob("*.json"):
            for s in load(p)["sections"]:
                manifests[p.stem, s["section"]] = s["slots"]
        entries = load(root / "payloads/kernel_limits_leaves.json")["rows"]
        for e in entries:
            slots = manifests[f"worker_{e['pool_tag']}_{e['worker_id']}", e["section"]]
            for i, s in enumerate(slots):
                if e["ms"][i] <= 0:
                    continue
                k = s["kind"]
                active[k] += 1
                if not any(e[f][i] > 0 for f in ("flops", "local_bytes", "network_bytes")):
                    missing_work[k] += 1
                    continue
                for policy in ("locked", "unlocked"):
                    classes[k, policy].add(e[policy]["bound"][i])
        peaks = load(dest / "raw/kernel_grid_peaks.json")["configs"]
        failed = Counter(s["kind"] for s in peaks if s["error"])
        for policy in ("unlocked", "locked"):
            infix = "" if policy == "unlocked" else "_batch_locked"
            pp = dest / f"payloads/optimality{infix}_waterfall.json"
            rp = dest / f"reports/optimality{infix}_report.json"
            if meta["source_reports_published"]:
                for f in (pp, rp):
                    assert sha(f) == sha(src / f.parent.name / f.name)
            report = load(rp)
            cluster = next(
                r for r in load(pp)["aggregate_kernel_ladders"] if r["level"] == "cluster"
            )
            assert "hardware_necessary" not in cluster["rungs"]
            r = [report["cluster"][f] * scale for f in FIELDS]
            g = [a - b for a, b in zip(r, r[1:])]
            assert min(g) > -1e-8 and abs(sum(g) + r[-1] - r[0]) < 1e-8
            base = dict(run=rid, stage=stage, policy=policy, unit=unit)
            runs.append(
                dict(
                    **base,
                    **dict(zip(RUNGS, r)),
                    **dict(zip(GAPS, g)),
                    tokens=tokens,
                    analyzer_wall_s=meta["analyzer_wall_s"],
                    sample_wall_s=meta["limits_sample_wall_s"],
                )
            )
            table = defaultdict(Counter)
            for leaf in cluster["kernels"]:
                k = leaf["kind"]
                b = block(k, leaf["name"])
                for field in FIELDS[2:]:
                    table[k, b][field] += leaf["rungs"][field] * scale
            for i, field in enumerate(FIELDS[2:], 2):
                assert abs(sum(v[field] for v in table.values()) - r[i]) < max(1e-8, r[i] * 1e-7)
            for (k, b), v in sorted(
                table.items(), key=lambda x: x[1]["sustained_limit"] - x[1]["per_config_best"]
            ):
                kinds.append(
                    dict(
                        **base,
                        kind=k,
                        block=b,
                        bound="/".join(sorted(classes[k, policy])) or "未判定",
                        sample_active_slots_kind=active[k],
                        sample_zero_work_slots_kind=missing_work[k],
                        grid_configs_failed_kind=failed[k],
                        **{kk: v[f] for kk, f in zip(RUNGS[2:], FIELDS[2:])},
                        kernel_gap=v["per_config_best"] - v["sustained_limit"],
                        power_gap=v["sustained_limit"] - v["achievable_limit"],
                    )
                )
            sources.append(
                dict(
                    run=rid,
                    policy=policy,
                    source=str(src),
                    report_sha256=sha(rp),
                    payload_sha256=sha(pp),
                    summary_sha256=sha(dest / "summary.json"),
                    raw_snapshot=str(dest / "raw"),
                    sampled_limits=str(root),
                    sample_rows=len(entries),
                    stride=report["meta"]["sample_stride"],
                    folded_rows=report["meta"]["sampled_rows"],
                    grid_configs=len(peaks),
                    missing_grid_configs=sum(failed.values()),
                    missing_kinds="|".join(sorted(failed)),
                    original_reports_published=meta["source_reports_published"],
                )
            )
    save("rungs.csv", runs)
    save("kinds.csv", kinds)
    save("sources.csv", sources)
    return runs


if __name__ == "__main__":
    reduce()
