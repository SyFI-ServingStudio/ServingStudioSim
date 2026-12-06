"""Join persistent-indexer B200 evidence to the simulator's per-shape decisions."""

import argparse
import csv
import gzip
import json
import sqlite3
from pathlib import Path
from statistics import median

from baseline import eval_points
from work import configs


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()} for row in rows
        )


def phases(root):
    for rec in records(root / "ledger.jsonl"):
        trace = json.loads(gzip.decompress((root / "traces" / rec["trace"]).read_bytes()))
        t = [
            rec[k]
            for k in (
                "load_us",
                "load_mma_us",
                "load_mma_tmem_us",
                "load_mma_tmem_max_us",
                "score_us",
                "total_us",
            )
        ]
        names = (
            "load_us",
            "mma_delta_us",
            "tmem_delta_us",
            "block_head_max_delta_us",
            "encode_store_delta_us",
            "merge_delta_us",
        )
        row = {
            k: rec[k]
            for k in (
                "batch",
                "rows",
                "context",
                "cache_bytes",
                "scheduled_paged_k_bytes",
                "compact_score_bytes",
                "library_key_floor_us",
                "flat_key_read_us",
                "mma_floor_us",
                "library_select_io_floor_us",
                "flat_select_read_us",
                "in_chain_score_us",
                "in_chain_select_us",
                "select_cold_us",
                "total_us",
            )
        }
        row.update(zip(names, [n - p for p, n in zip([0] + t, t)]))
        row.update({f"loader_{k}_us": v for k, v in rec["loader_controls"].items()})
        for kernel, names in (
            ("scorer", ("setup", "until_first_result", "first_to_last_result", "drain")),
            ("merge", ("load_transpose", "radix", "prefix", "emit")),
        ):
            for i, name in enumerate(names):
                ns = [w[i + 1] - w[i] for sm in trace[kernel] for w in sm if w[i] and w[i + 1]]
                row[f"{kernel}_warp_{name}_us"] = median(ns) / 1000
        yield row


def decisions(phase, root, db):
    all_configs = configs("NVIDIA B200")
    config = dict(all_configs)
    kind = "fused_block_indexer_" + phase
    rows = records(root / (phase + ".jsonl"))
    decode = phase == "decode"
    old = (
        {(r["batch"], r["context"]): r for r in records(root / "decode-schedules.jsonl")}
        if decode
        else {}
    )
    if decode:
        previous = {(r["batch"], r["context"]): r for r in records(root.parent / "paired.jsonl")}
        paired = {(r["batch"], r["context"]) for r in rows}
        for key, measured in old.items():
            if key not in paired:
                rows.append(
                    dict(
                        batch=key[0],
                        rows=9,
                        context=key[1],
                        chain_us=previous[key]["paired_chain_us"],
                        fused_us=measured["persistent_tiles"],
                    )
                )
    args = [
        dict(batch_size=r["batch"], context_len=r["context"])
        if decode
        else dict(num_queries=r["rows"], context_len=r["context"])
        for r in rows
    ]
    query_count = [r["batch"] * r["rows"] for r in rows]
    # Mirror ChunkWork for a single prefill piece and decode_work for a causal group.
    contexts = [r["context"] - (r["rows"] - 1) // 2 if decode else r["context"] for r in rows]
    mean_keys = [
        c // 4 if decode else sum((c - j) // 4 for j in range(r["rows"])) // r["rows"]
        for c, r in zip(contexts, rows)
    ]
    logits_kind = "dsa_paged_mqa_logits_decode" if decode else "mqa_logits_prefill_chunk"
    logits_points = (
        [dict(batch_size=r["batch"], context_len=n) for r, n in zip(rows, mean_keys)]
        if decode
        else args
    )
    logits = eval_points(logits_kind, config[logits_kind], logits_points, db)
    block = eval_points(
        "candidate_block_max",
        config["candidate_block_max"],
        [dict(num_queries=q, context_len=c) for q, c in zip(query_count, contexts)],
        db,
    )
    topk = eval_points(
        "deep_select_topk",
        config["deep_select_topk"],
        [dict(num_rows=q, row_len=(k + 3) // 4) for q, k in zip(query_count, mean_keys)],
        db,
    )
    pred = {
        cfg["backends"][0]: eval_points(kind, cfg, args, db)
        for k, cfg in all_configs
        if k == kind and (not decode or cfg["next_n"] == 9)
    }
    axis = "batch_size" if decode else "num_queries"
    with sqlite3.connect(f"file:{db / (kind + '.db')}?mode=ro", uri=True) as con:
        direct = {
            (a, c): t * 1000
            for a, c, t in con.execute(
                f"SELECT {axis},context_len,time_ms FROM {kind} WHERE gpu_name='NVIDIA B200' "
                "AND backend='persistent_tiles' AND is_outlier=0"
                + (" AND next_n=9" if decode else "")
            )
        }
    for i, r in enumerate(rows):
        estimates = {k: v[i] for k, v in pred.items()}
        estimates["chain"] = logits[i] + block[i] + topk[i]
        measured = {"persistent_tiles": r["fused_us"], "chain": r["chain_us"]}
        if decode:
            matched = old[r["batch"], r["context"]]
            measured.update(
                {k: matched[k] for k in ("cooperative_grid", "split_context", "persistent_tiles")}
            )
        pick = min(estimates, key=estimates.get)
        best = min(measured, key=measured.get)
        exact = direct[args[i][axis], r["context"]]
        yield dict(
            batch=r["batch"],
            rows=r["rows"],
            context=r["context"],
            **{k + "_predicted_us": v for k, v in estimates.items()},
            **{k + "_measured_us": v for k, v in measured.items()},
            direct_persistent_us=exact,
            cache_error_percent=100 * (estimates["persistent_tiles"] / exact - 1),
            sim_winner=pick,
            measured_winner=best,
            selected_us=measured[pick],
            routing_penalty_us=measured[pick] - measured[best],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("tools/m4-indexer/results/round2"))
    p.add_argument("--db", type=Path, default=Path("profiling/profile_db"))
    p.add_argument("--phases-only", action="store_true")
    args = p.parse_args()
    write(args.results / "phase-ledger.csv", list(phases(args.results)))
    if not args.phases_only:
        for phase in ("decode", "prefill"):
            write(
                args.results / (phase + "-decisions.csv"),
                list(decisions(phase, args.results, args.db)),
            )
