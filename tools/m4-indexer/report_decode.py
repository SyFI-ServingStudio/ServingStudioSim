"""Join the exact B200 measurements, Rust cache predictions and phase measurements."""

import argparse
import csv
import json
import math
import sqlite3
from pathlib import Path

from baseline import eval_points
from work import DECODE_TARGETS, configs

KIND = "fused_block_indexer_decode"
BACKENDS = ("split_context", "cooperative_grid")


def load_jsonl(path):
    # Some versions of the incumbent compiler print build messages to stdout.
    return {
        (row["batch"], row["context"]): row
        for line in path.read_text().splitlines()
        if line.startswith("{")
        for row in [json.loads(line)]
    }


def build(db_dir, logs):
    baseline = json.loads((logs / "baseline.json").read_text())["decode"]
    chains = {
        (r["batch"], r["context"]): sum(r[k] for k in r if k not in ("batch", "context"))
        for r in baseline
    }
    ledger = load_jsonl(logs / "ledger.jsonl")
    paired = load_jsonl(logs / "paired.jsonl")
    points = [dict(batch_size=b, context_len=c) for b, c in DECODE_TARGETS]
    configs_by_backend = {
        c["backends"][0]: c for k, c in configs("NVIDIA B200") if k == KIND and c["next_n"] == 9
    }
    query = {k: eval_points(KIND, configs_by_backend[k], points, db_dir) for k in BACKENDS}
    combined = dict(configs_by_backend[BACKENDS[0]], backends=list(BACKENDS))
    cache_min = eval_points(KIND, combined, points, db_dir)
    repeat = ledger[10, 154000]["mma_repeat_us"]
    mma_pfs = (
        math.ceil(154000 / 512) * 10 * 2 * 128 * 144 * 128 * 64 / ((repeat[1] - repeat[0]) * 1e9)
    )
    with sqlite3.connect(f"file:{db_dir / (KIND + '.db')}?mode=ro", uri=True) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        values = {
            (b, c, k): t * 1000
            for b, c, k, t in conn.execute(
                f"SELECT batch_size,context_len,backend,time_ms FROM {KIND} "
                "WHERE gpu_name='NVIDIA B200' AND next_n=9 AND is_outlier=0"
            )
        }
    for i, (b, c) in enumerate(DECODE_TARGETS):
        phases, pair = ledger[b, c], paired[b, c]
        direct = {k: values[b, c, k] for k in BACKENDS}
        db_time = min(direct.values())
        work = 2 * 16 * 128 * b * sum((c - r) // 4 for r in range(9))
        loader = phases["loader_controls_us"]
        use_fused = cache_min[i] < chains[b, c]
        selected_us = pair["fused_us"] if use_fused else pair["paired_chain_us"]
        best_paired = min(pair["fused_us"], pair["paired_chain_us"])
        yield dict(
            requests=b,
            context_tokens=c,
            rows_per_request=9,
            cache_bytes=phases["cache_bytes"],
            physical_page_bytes=b * math.ceil((c // 4) / 64) * 4352,
            flat_library_us=phases["floor_library_us"],
            flat_read_us=min(phases["cold_reads_us"]),
            mma_rate_pf_s=mma_pfs,
            mma_floor_us=work / (mma_pfs * 1e9),
            split_db_us=direct[BACKENDS[0]],
            cooperative_db_us=direct[BACKENDS[1]],
            split_cache_us=query[BACKENDS[0]][i],
            cooperative_cache_us=query[BACKENDS[1]][i],
            fused_cache_us=cache_min[i],
            fused_cache_error_pct=100 * (cache_min[i] / db_time - 1),
            chain_cache_us=chains[b, c],
            sim_winner="fused" if use_fused else "chain",
            paired_winner="fused" if pair["fused_us"] < pair["paired_chain_us"] else "chain",
            route_penalty_us=selected_us - best_paired,
            paired_fused_us=pair["fused_us"],
            paired_fused_backend=pair["mode"],
            paired_chain_us=pair["paired_chain_us"],
            schedule_once_us=pair["shared_schedule_us"],
            paired_speedup=pair["paired_chain_us"] / pair["fused_us"],
            diagnostic_mode=phases["mode"],
            empty_grid_us=loader["empty"],
            aliased_page_delta_us=loader["aliased"] - loader["empty"],
            unique_page_delta_us=loader["contiguous"] - loader["aliased"],
            scatter_delta_us=loader["scattered"] - loader["contiguous"],
            paged_loader_us=phases["phase_us"][0],
            **{
                name: new - old
                for name, old, new in zip(
                    (
                        "mma_delta_us",
                        "tensor_readout_delta_us",
                        "head_max_delta_us",
                        "encode_delta_us",
                        "select_delta_us",
                    ),
                    phases["phase_us"],
                    phases["phase_us"][1:],
                )
            },
            diagnostic_total_us=phases["phase_us"][-1],
            production_repeat_us=phases["production_us"],
            cuda_graph_us=phases["graph_us"],
            score_fp32_recall=phases["score_fp32_recall"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-dir", type=Path, default=Path("profiling/profile_db"))
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(build(args.db_dir, args.logs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )
