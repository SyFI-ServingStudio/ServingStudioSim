"""Measure a GPU's sustained GEMM TFLOP/s and copy GB/s for ``gpu/spec.json``.

The optimality analyzer's R4a rung (sustained limit) prices compute work at the
best rate a GEMM of the same dtype holds when the GPU runs it back to back, and
memory work at the best rate a large copy holds. That differs from the peak rows
in ``profile.db``: those are timed with an L2 flush and host dispatch between
launches, so a short kernel runs on a partly idle board and keeps clocks a
continuous workload cannot hold under the power limit.

The fastest row is therefore the wrong kernel to replay. On a 1000 W B200 the
fastest FP8 row (a ~100 us 2048x16384x5120 GEMM, 3.52 PF at ~1.7 GHz) holds
2.68 PF back to back, while a larger 8192x16384x5120 GEMM of the same backend,
whose cycles are better used, holds 2.78 PF. The power limiter acts within about
a millisecond, so rows of a millisecond or longer already read close to their
sustained rate.

So for each dtype this measures a few candidate rows and keeps the best
sustained rate. Per backend the candidates are:

- the fastest row,
- the fastest row lasting at least ``LONG_ROW_MS``,
- the row with the most work (FLOPs).

Each candidate's shape and backend is replayed from a CUDA graph with no L2
flush (``python -m profiling measure --cuda-graph --no-clear-l2``); its rate over
the window's last second is its sustained rate. The copy uses the same rule over
``elementwise`` copy rows of at least ``MIN_COPY_INPUT_BYTES`` (work = bytes).
A candidate whose backend cannot run here is skipped.

Run on an idle GPU of the target model (through Slurm where available), from
the ServingStudioSim root::

    uv run python gpu/measure_sustained.py --gpu-name "NVIDIA B200" --write

``--write`` stores ``{"tflops": {dtype: ...}, "copy_gbps": ...}`` as the
``sustained`` block of the matching ``gpu/spec.json`` entry. Every candidate's
rate, SM clock and power, and the winner per dtype, go to
``<output-dir>/sustained.json`` and stdout; per-candidate trend CSVs and
telemetry go under ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import statistics
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from profiling.db.achievable import MIN_COPY_INPUT_BYTES  # noqa: E402
from profiling.db.layout import configured_root, kind_file  # noqa: E402

SPEC_PATH = ROOT / "gpu" / "spec.json"

# The power limiter settles within about a millisecond, so a row this long was
# already timed near its sustained clock.
LONG_ROW_MS = 1.0

_GEMM_CANDIDATES = """
    WITH ranked AS (
        SELECT dtype, backend, m, n, k, tflops,
            ROW_NUMBER() OVER (PARTITION BY dtype, backend
                               ORDER BY tflops DESC) AS fastest,
            ROW_NUMBER() OVER (PARTITION BY dtype, backend
                               ORDER BY time_ms >= :long_ms DESC, tflops DESC) AS fastest_long,
            ROW_NUMBER() OVER (PARTITION BY dtype, backend
                               ORDER BY 1.0 * m * n * k DESC, tflops DESC) AS largest
        FROM single_gemm
        WHERE gpu_name = :gpu AND is_outlier = 0
    )
    SELECT DISTINCT dtype, backend, m, n, k, tflops FROM ranked
    WHERE fastest = 1 OR fastest_long = 1 OR largest = 1
    ORDER BY dtype, backend, tflops DESC
"""

_COPY_CANDIDATES = """
    WITH ranked AS (
        SELECT backend, input_size_bytes, memory_bandwidth_gbps,
            ROW_NUMBER() OVER (PARTITION BY backend
                               ORDER BY memory_bandwidth_gbps DESC) AS fastest,
            ROW_NUMBER() OVER (PARTITION BY backend
                               ORDER BY time_ms >= :long_ms DESC,
                                        memory_bandwidth_gbps DESC) AS fastest_long,
            ROW_NUMBER() OVER (PARTITION BY backend
                               ORDER BY input_size_bytes DESC,
                                        memory_bandwidth_gbps DESC) AS largest
        FROM elementwise
        WHERE gpu_name = :gpu AND is_outlier = 0
          AND input_size_bytes = output_size_bytes AND input_size_bytes >= :min_bytes
    )
    SELECT DISTINCT backend, input_size_bytes, memory_bandwidth_gbps FROM ranked
    WHERE fastest = 1 OR fastest_long = 1 OR largest = 1
    ORDER BY backend, memory_bandwidth_gbps DESC
"""


def _rows(path: Path, sql: str, params: dict[str, Any]) -> list[sqlite3.Row]:
    if not path.is_file():
        return []
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def gemm_candidates(db: Path, gpu_name: str) -> dict[str, list[dict[str, Any]]]:
    """Candidate ``single_gemm`` rows per dtype (see the module docstring)."""
    by_dtype: dict[str, list[dict[str, Any]]] = {}
    params = {"gpu": gpu_name, "long_ms": LONG_ROW_MS}
    for row in _rows(kind_file(db, "single_gemm"), _GEMM_CANDIDATES, params):
        by_dtype.setdefault(row["dtype"], []).append(
            {
                "backend": row["backend"],
                "shape": {"m": row["m"], "n": row["n"], "k": row["k"]},
                "burst_tflops": row["tflops"],
            }
        )
    return by_dtype


def copy_candidates(db: Path, gpu_name: str) -> list[dict[str, Any]]:
    """Candidate ``elementwise`` copy rows (see the module docstring)."""
    params = {"gpu": gpu_name, "long_ms": LONG_ROW_MS, "min_bytes": MIN_COPY_INPUT_BYTES}
    return [
        {
            "backend": row["backend"],
            "input_size_bytes": row["input_size_bytes"],
            "burst_gbps": row["memory_bandwidth_gbps"],
        }
        for row in _rows(kind_file(db, "elementwise"), _COPY_CANDIDATES, params)
    ]


def _measure(table: str, backend: str, spec: dict, out: Path, duration_s: float) -> dict:
    """Back-to-back CUDA-graph window: last-second kernel ms, SM MHz and power."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "profiling",
            "measure",
            table,
            "--backend",
            backend,
            "--spec",
            json.dumps(spec),
            "--cuda-graph",
            "--no-clear-l2",
            "--duration-s",
            str(duration_s),
            "--output-dir",
            str(out),
        ],
        cwd=ROOT,
        check=True,
    )
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    result = {"ms": float(summary["runtime_ms"]["last_1s_mean"])}
    telemetry = out / "telemetry.csv"
    if telemetry.is_file():
        with telemetry.open(encoding="utf-8") as handle:
            busy = [r for r in csv.DictReader(handle) if int(r["runtime_count"] or 0) > 0]
        # The samples taken while the last second's launches ran (20 Hz default).
        interval = summary["metadata"].get("telemetry_interval_s") or 0.05
        last = busy[-max(1, round(1.0 / interval)) :]
        if last:
            result["sm_mhz"] = statistics.median(float(r["sm_clock_mhz"]) for r in last)
            result["power_w"] = statistics.median(float(r["power_w"]) for r in last)
    return result


def _best(measured: list[dict[str, Any]], rate: str) -> dict[str, Any] | None:
    ok = [c for c in measured if rate in c]
    return max(ok, key=lambda c: c[rate]) if ok else None


def measure_gemm(
    dtype: str, candidates: list[dict[str, Any]], duration_s: float, output_dir: Path
) -> list[dict[str, Any]]:
    """Each candidate with its sustained TFLOP/s; a candidate that fails has none."""
    measured = []
    for cand in candidates:
        shape = cand["shape"]
        label = f"{cand['backend']}_{shape['m']}x{shape['n']}x{shape['k']}"
        try:
            run = _measure(
                "single_gemm",
                cand["backend"],
                {**shape, "dtype": dtype},
                output_dir / f"gemm_{dtype}" / label,
                duration_s,
            )
        except subprocess.CalledProcessError:
            # A backend whose profiling env is not provisioned here.
            print(f"skipped {dtype} {label}: measure failed", file=sys.stderr)
            measured.append(cand)
            continue
        flops = 2 * shape["m"] * shape["n"] * shape["k"]
        tflops = flops / (run["ms"] * 1e-3) / 1e12
        measured.append({**cand, **run, "tflops": tflops})
        print(f"{dtype} {label}: burst {cand['burst_tflops']:.0f} -> sustained {tflops:.0f} TF")
    return measured


def measure_copy(
    candidates: list[dict[str, Any]], duration_s: float, output_dir: Path
) -> list[dict[str, Any]]:
    """Each copy candidate with its sustained GB/s (read + write)."""
    measured = []
    for cand in candidates:
        size = cand["input_size_bytes"]
        label = f"{cand['backend']}_{size}"
        spec = {"input_size_bytes": size, "output_size_bytes": size}
        try:
            run = _measure(
                "elementwise", cand["backend"], spec, output_dir / "copy" / label, duration_s
            )
        except subprocess.CalledProcessError:
            print(f"skipped copy {label}: measure failed", file=sys.stderr)
            measured.append(cand)
            continue
        gbps = 2 * size / (run["ms"] * 1e-3) / 1e9
        measured.append({**cand, **run, "gbps": gbps})
        print(f"copy {label}: burst {cand['burst_gbps']:.0f} -> sustained {gbps:.0f} GB/s")
    return measured


def write_spec(gpu_name: str, sustained: dict) -> None:
    document = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    for gpu in document["gpus"]:
        if gpu_name == gpu["name"] or gpu_name in gpu.get("aliases", []):
            gpu["sustained"] = sustained
            break
    else:
        raise SystemExit(f"{gpu_name!r} matches no gpu/spec.json entry")
    SPEC_PATH.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gpu-name", required=True, help='profile.db gpu_name, e.g. "NVIDIA B200".'
    )
    parser.add_argument("--duration-s", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/sustained"))
    parser.add_argument("--write", action="store_true", help="Store the result in gpu/spec.json.")
    args = parser.parse_args(argv)

    # nvidia-smi, not torch: a CUDA context here would hold memory on the card
    # and make `profiling measure` reject it as busy. nvidia-smi ignores
    # CUDA_VISIBLE_DEVICES, so name the first visible device explicitly.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    observed = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", f"--id={visible}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if observed != args.gpu_name:
        raise SystemExit(f"visible GPU is {observed!r}, not {args.gpu_name!r}")

    db = configured_root()
    gemm = {
        dtype: measure_gemm(dtype, candidates, args.duration_s, args.output_dir)
        for dtype, candidates in sorted(gemm_candidates(db, args.gpu_name).items())
    }
    copy = measure_copy(copy_candidates(db, args.gpu_name), args.duration_s, args.output_dir)

    winners = {dtype: _best(measured, "tflops") for dtype, measured in gemm.items()}
    copy_winner = _best(copy, "gbps")
    sustained = {
        "tflops": {d: round(w["tflops"]) for d, w in winners.items() if w is not None},
        "copy_gbps": round(copy_winner["gbps"]) if copy_winner is not None else None,
    }
    report = {
        "gpu_name": args.gpu_name,
        "sustained": sustained,
        "winners": {**winners, "copy": copy_winner},
        "candidates": {**gemm, "copy": copy},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sustained.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("gpu_name", "sustained", "winners")}, indent=2))
    if args.write:
        write_spec(args.gpu_name, sustained)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
