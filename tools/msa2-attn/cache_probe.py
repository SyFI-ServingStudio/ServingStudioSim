"""Generate independent prefill holdouts or compare them with the real Rust evaluator."""

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

KIND = "sparse_shared_kv_mqa_attention"
# Eligible prefill implementations. The TRTLLM wrapper mishandles duplicate tail pages.
BACKENDS = ["triton", "sm100_paged_umma"]
# Chosen before profiling the refined grid. Physical pairs are (rows, prefix).
PROBES = [
    (7, 400),
    (12, 6000),
    (26, 1900),
    (39, 60000),
    (58, 12288),
    (71, 1024),
    (105, 32000),
    (152, 18000),
    (246, 75000),
    (303, 5000),
    (470, 850),
    (705, 30000),
    (1400, 0),
    (2700, 950),
    (5400, 20000),
    (13000, 44000),
]


def config(h, gpu):
    return dict(
        num_q_heads=h,
        qk_dim=256,
        rope_dim=64,
        v_dim=192,
        block_size=16,
        top_k_blocks=128,
        rows_per_request=0,
        kv_dtype="fp8_e4m3",
        q_dtype="fp8_e4m3",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="NVIDIA B200")
    p.add_argument("--work", type=Path)
    p.add_argument("--include-fa4", action="store_true")
    p.add_argument(
        "--workload-targets",
        type=Path,
        help="Use per-deployment rows and end_context from the workload CSV for the probes.",
    )
    p.add_argument("--measured-db", type=Path)
    p.add_argument("--sim", default="target/release/simulator")
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    coords = [dict(num_rows=r, context_len=r + prefix) for r, prefix in PROBES]
    coordinates = {16: coords, 128: coords}
    if a.workload_targets:
        coordinates = {16: [], 128: []}
        with a.workload_targets.open() as file:
            for row in csv.DictReader(file):
                heads = {"tp8": 16, "dp8": 128}[row["deployment"]]
                coordinates[heads].append(
                    dict(num_rows=int(row["rows"]), context_len=int(row["end_context"]))
                )
    if a.work:
        specs = [config(h, a.gpu) | q for h, points in coordinates.items() for q in points]
        units = [dict(kernel_kind=KIND, backend=b, gpu_name=a.gpu, specs=specs) for b in BACKENDS]
        if a.include_fa4:
            units.append(
                dict(
                    kernel_kind=KIND,
                    backend="fa4_paged_prefill",
                    gpu_name=a.gpu,
                    specs=[s for s in specs if s["num_q_heads"] == 128],
                )
            )
        a.work.write_text(json.dumps(dict(schema_version=1, units=units)) + "\n")
    if a.measured_db and a.csv:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cache-fidelity-analyzer"))
        import cache_fidelity as cf

        src = sqlite3.connect(a.measured_db / (KIND + ".db"))
        with a.csv.open("w") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(["heads", "rows", "end_context", "true_best_us", "estimated_us", "ratio"])
            for h, coords in coordinates.items():
                backends = BACKENDS + (["fa4_paged_prefill"] if a.include_fa4 and h == 128 else [])
                cfg = config(h, a.gpu) | dict(backends=backends, gpu_name=a.gpu)
                predicted = cf.eval_kind(a.sim, KIND, cfg, coords)
                for pt, prediction in zip(coords, predicted, strict=True):
                    r, c = pt["num_rows"], pt["context_len"]
                    placeholders = ", ".join("?" for _ in backends)
                    n, ms = src.execute(
                        f"SELECT count(*), min(time_ms) FROM {KIND} WHERE num_rows=? "
                        "AND context_len=? AND num_q_heads=? AND rows_per_request=0 AND gpu_name=? "
                        f"AND backend IN ({placeholders})",
                        (r, c, h, a.gpu, *backends),
                    ).fetchone()
                    assert n == len(backends), (pt, h, n)
                    w.writerow(
                        (
                            h,
                            r,
                            c,
                            ms * 1000,
                            prediction["time_ms"] * 1000,
                            prediction["time_ms"] / ms,
                        )
                    )
