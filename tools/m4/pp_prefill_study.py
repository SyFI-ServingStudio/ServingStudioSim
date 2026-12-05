"""Reproduce the PP8 timing-predict comparison on the node-wide 8192-row grid.

Run from the simulator checkout. Requires the B200 PP8 preset's measured DBs.
The stage clock follows pipeline_stage_worker.rs, with eight batches in flight.
"""

import argparse
import csv
import gzip
import itertools
import json
import math
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from launcher.exec import _build_subprocess_env
from profiling.db.layout import configured_root

CHUNK = 8192
PREFIXES = (0, 65536, 131072, 262144, 458752)
PRESET = Path("presets/minimax_m4/minimax_m4_b200_pp8_prefill_b300_budget.yaml")


def cases():
    for prefix in range(0, max(PREFIXES), CHUNK):
        yield "lone", prefix, [(prefix, CHUNK)]
    for requests in (2, 8):
        for prefix in PREFIXES:
            yield f"loaded_{requests}", prefix, [(prefix, CHUNK // requests)] * requests


def stage_leaves(section):
    """Weight each executable slot by its layer repetitions."""

    def walk(index, repeats=1):
        op, data = next(iter(section["nodes"][index].items()))
        if op == "Leaf":
            yield data, repeats
            return
        if op not in ("Sum", "Scale"):
            raise ValueError(f"Unexpected PP8 cost operation {op}")
        children = data["children"]
        for child in range(children["start"], children["end"]):
            yield from walk(child, repeats * data.get("n", 1))

    return [list(walk(section["node_labels"].index(f"stage_{i}"))) for i in range(8)]


def completions(batches, transfer_ms):
    starts, ends = [0.0] * 8, [0.0] * 8
    window = [0.0] * 8
    for batch, stages in enumerate(batches):
        ends[0] = max(ends[0], window[batch % 8]) + stages[0]
        for i in range(1, 8):
            pull = max(ends[i - 1], starts[i])
            starts[i] = max(pull + transfer_ms, ends[i])
            ends[i] = starts[i] + stages[i]
        window[batch % 8] = ends[-1]
        yield ends[-1]


def write_csv(file, header, rows):
    with file.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--read-only", action="store_true", help="reuse the timing-predict log")
    parser.add_argument(
        "--compute-only", action="store_true", help="write stage times before the P2P measurement"
    )
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    grid = list(cases())
    run_dir = root / "timing-B200"
    if not args.read_only:
        group = yaml.safe_load(PRESET.read_text())["pools"]["stage"]["groups"][0]
        case_file = root / "cases.json"
        case_file.write_text(
            json.dumps([{"groups": [{"prefill_chunk_pairs": p}]} for _, _, p in grid])
        )
        config = dict(
            arch={"iter": group["arch"]},
            gpu=group["gpu"],
            log_dir=str(run_dir),
            cases_file=str(case_file),
        )
        config_file = root / "timing-config.json"
        config_file.write_text(json.dumps(config))
        env = dict(_build_subprocess_env(), SERVINGSTUDIO_NO_GPU="1", CUDA_VISIBLE_DEVICES="")
        subprocess.run(
            ["target/release/simulator", "timing-predict", config_file], env=env, check=True
        )
    raw = run_dir / "raw"
    manifest = raw / "cost_manifest/worker_predict_0.json"
    if manifest.exists():
        contents = manifest.read_bytes()
    else:
        contents = gzip.decompress(manifest.with_suffix(".json.gz").read_bytes())
    section = json.loads(contents)["sections"][0]
    rows = pq.read_table(raw / "cost_log/worker_predict_0.parquet").to_pylist()
    stage_rows, ledger, clocks = [], [], []
    leaves = stage_leaves(section)
    for (mode, prefix, pairs), row in zip(grid, rows, strict=True):
        group = row["groups"][0]
        assert list(zip(group["prefill_prefix_lens"], group["prefill_append_lens"])) == pairs
        stages = []
        for stage, slots in enumerate(leaves):
            by_kind = defaultdict(float)
            for slot, repeats in slots:
                by_kind[section["slots"][slot]["kind"]] += row["slot_time_ms"][slot] * repeats
            stages.append(sum(by_kind.values()))
            if mode == "loaded_2":
                ledger.extend([prefix, stage, kind, ms] for kind, ms in by_kind.items() if ms)
        assert math.isclose(sum(stages), row["total_time_ms"], rel_tol=2e-6)
        assert all(not (v & 4) for v in row["slot_coverage"])
        clocks.append(stages)
        stage_rows.append([mode, prefix, *stages])
    write_csv(
        root / "b200-stage-ms.csv",
        ["mode", "prefix", *(f"stage_{i}" for i in range(8))],
        stage_rows,
    )
    write_csv(root / "b200-loaded2-ledger.csv", ["prefix", "stage", "kind", "ms"], ledger)
    if args.compute_only:
        return
    message_bytes = 3 * 2 * 7168 * CHUNK
    db = configured_root() / "p2p_intra.db"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        matches = conn.execute(
            "SELECT time_ms FROM p2p_intra WHERE gpu_name='NVIDIA B200' AND backend='nccl' "
            "AND dtype='bf16' AND fabric='nvlink' AND message_size_bytes=?",
            (message_bytes,),
        ).fetchall()
    if len(matches) != 1:
        raise ValueError(
            f"Expected one B200 P2P measurement for {message_bytes} bytes, got {matches}"
        )
    transfer_ms = matches[0][0]
    summary = []
    lone = [stages for stages, (mode, _, _) in zip(clocks, grid) if mode == "lone"]
    for i, finish in enumerate(completions(lone, transfer_ms), start=1):
        if i * CHUNK in PREFIXES:
            summary.append(["pp8", "lone", i * CHUNK, "ttft_seconds", finish / 1000])
    for stages, (mode, prefix, _) in zip(clocks, grid):
        if mode == "lone":
            continue
        # Measure 1024 post-warmup batches, an integer multiple of the window.
        elapsed = list(completions(itertools.repeat(stages, 1040), transfer_ms))
        rate = CHUNK * 1024 * 1000 / (elapsed[-1] - elapsed[15])
        summary.append(["pp8", mode, prefix, "tokens_per_second", rate])
    write_csv(root / "b200-summary.csv", ["layout", "mode", "tokens", "metric", "value"], summary)


if __name__ == "__main__":
    main()
