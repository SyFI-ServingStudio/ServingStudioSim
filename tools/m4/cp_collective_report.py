"""Compare the fitted collective cache with independent B200 payload measurements."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from profiling.gpu_catalog import resolve_gpu_spec


def kernel_query(binary, op, config, db, **args):
    env = dict(os.environ, SERVINGSTUDIO_NO_GPU="1", VIBESIM_PROFILE_DB=str(db.resolve()))
    request = dict(op=op, kind="fixed_collective", config=config, **args)
    result = subprocess.run(
        [sys.executable, "-m", "launcher.kernel_query", "--simulator", str(binary.resolve())],
        input=json.dumps(request), text=True, capture_output=True, env=env,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--simulator", type=Path, default=Path("target/release/simulator"))
    args = parser.parse_args()
    db = args.directory / "db"
    with sqlite3.connect(f"file:{db}/fixed_collective.db?mode=ro", uri=True) as conn:
        data = conn.execute(
            "SELECT operation,num_gpus,bytes_per_peer,time_ms,busbw_gbps FROM fixed_collective "
            "WHERE gpu_name=? AND backend='nccl' AND is_outlier=0 ORDER BY operation,num_gpus,bytes_per_peer",
            [args.gpu],
        ).fetchall()
    curves = {}
    for op, ranks, size, ms, bw in data:
        curves.setdefault((op, ranks), {})[size] = (ms, bw)
    if not curves:
        raise ValueError(f"No measured {args.gpu} collective curves in {db}")
    gpu = resolve_gpu_spec(args.gpu)
    if gpu is None or gpu.interconnect_one_way_gbps is None:
        raise ValueError(f"Missing one-way link bandwidth for {args.gpu}")
    link_gbps = gpu.interconnect_one_way_gbps
    results = []
    for (op, ranks), rows in curves.items():
        config = dict(backends=["nccl"], gpu_name=args.gpu, operation=op, num_gpus=ranks, fabric="nvlink")
        axis = kernel_query(args.simulator, "grid", config, db)["grid_axes"][0]
        if not set(axis) <= set(rows):
            raise ValueError(f"Missing {op}/{ranks} grid sizes: {set(axis)-set(rows)}")
        query = [dict(bytes_per_peer=n) for n in rows]
        probes = kernel_query(args.simulator, "eval", config, db, query_points=query)["results"]
        fastest_us = min(ms * 1000 for ms, _ in rows.values())
        peak_gbps = max(bw for _, bw in rows.values())
        for probe in probes:
            size = probe["input"]["bytes_per_peer"]
            measured_ms, bw = rows[size]
            wire = size if op == "broadcast" else size * (ranks - 1)
            delta = (probe["time_ms"] / measured_ms - 1) * 100
            if probe["coverage"] or (size in axis and abs(delta) > 0.01):
                raise ValueError(f"Coverage or exact-point disagreement: {op}/{ranks} {probe}")
            results.append(dict(operation=op, ranks=ranks, bytes_per_peer=size, wire_bytes_per_rank=wire,
                                measured_us=measured_ms * 1000, cache_us=probe["time_ms"] * 1000,
                                holdout=size not in axis, delta_pct=delta, busbw_gbps=bw,
                                link_floor_us=wire / (1000 * link_gbps),
                                empirical_floor_us=max(fastest_us, wire / (1000 * peak_gbps))))
    output = args.directory / "cache-validation.csv"
    with output.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} points, {sum(row['holdout'] for row in results)} independent holdouts: {output}")


if __name__ == "__main__":
    main()
