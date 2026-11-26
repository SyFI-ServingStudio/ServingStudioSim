"""Compare `phase-breakdown` across deployments over one sim-time window.

    uv run python analyzer/python/optimality/phase_compare.py \
        --window-start-min 30 --window-end-min 90 --out <out_dir> \
        colo=<run_dir> colo_delay=<run_dir> pd=<run_dir> phase=<run_dir>

Each run is analyzed in `<out_dir>/<label>/` (its `raw/` is a symlink to the run's
`raw/`, so the source run directories are never written), with the release
`analyze` binary running only the `phase-breakdown` subject at the given window.
The script then writes, under `<out_dir>/`:

- `phase_compare.md` / `.csv` — one row per (deployment, pool): Real, idle, and per
  class busy / imbalance / balanced, mixed shared leaves, closure error; the
  deployment's window tokens and GPU·s per 1M output / computed prefill tokens;
  and one kernel-group table per class (GPU·s per deployment);
- `phase_compare.png` / `phase_compare_per_1m_output.png` — the
  `phase_breakdown_plot` figure with one bar per (deployment, pool).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimality.phase_breakdown_plot import CLASSES, draw_breakdown  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT = "phase_breakdown_report.json"
PAYLOAD = "phase_breakdown.json"


def raw_dir(run_dir: Path) -> Path:
    raw = run_dir / "raw"
    return raw if raw.is_dir() else run_dir


def analyze(
    binary: Path, label: str, run_dir: Path, out: Path, window: tuple[float, float] | None
) -> Path:
    work = out / label
    work.mkdir(parents=True, exist_ok=True)
    link = work / "raw"
    target = raw_dir(run_dir).resolve()
    if link.is_symlink() or link.exists():
        if link.resolve() != target:
            raise SystemExit(f"{link} already points at {link.resolve()}, not {target}")
    else:
        link.symlink_to(target)
    command = [str(binary), "run", str(work), "phase-breakdown"]
    if window is not None:
        command += ["--window-start-min", str(window[0]), "--window-end-min", str(window[1])]
    subprocess.run(command, check=True)
    return work


def pool_rows(label: str, report: dict) -> list[dict]:
    tokens = report["tokens"]
    normalized = report["normalized"]
    rows = []
    scopes = [("cluster", report["cluster"])] + [
        (pool["pool_tag"], pool) for pool in report["pools"]
    ]
    for pool_tag, scope in scopes:
        row = {
            "deployment": label,
            "pool": pool_tag,
            "gpus": scope["gpu_count"],
            "real_gpu_s": scope["real_gpu_s"],
            "idle_gpu_s": scope["idle_gpu_s"],
        }
        for class_name in CLASSES:
            entry = scope["classes"][class_name]
            row[f"{class_name}_busy_gpu_s"] = entry["busy_gpu_s"]
            row[f"{class_name}_imbalance_gpu_s"] = entry["imbalance_gpu_s"]
            row[f"{class_name}_balanced_gpu_s"] = entry["balanced_gpu_s"]
        mixed_phase = scope["classes"]["mixed"]["leaf_phase_gpu_s"]
        row["mixed_prefill_leaves_gpu_s"] = mixed_phase["prefill"]
        row["mixed_decode_leaves_gpu_s"] = mixed_phase["decode"]
        row["mixed_shared_leaves_gpu_s"] = mixed_phase["shared"]
        row["empty_busy_gpu_s"] = scope["classes"]["empty"]["busy_gpu_s"]
        row["unfolded_gpu_s"] = sum(scope["classes"][c]["unfolded_gpu_s"] for c in scope["classes"])
        row["closure_error_gpu_s"] = scope["closure_error_gpu_s"]
        if pool_tag == "cluster":
            row["output_tokens"] = tokens["output_tokens"]
            row["computed_prefill_tokens"] = tokens["computed_prefill_tokens"]
            row["real_per_1m_output_tokens"] = normalized["real_per_1m_output_tokens"]
            row["real_per_1m_prefill_tokens"] = normalized["real_per_1m_prefill_tokens"]
        rows.append(row)
    return rows


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.1f}" if abs(value) >= 1 or value == 0 else f"{value:.3g}"
    return str(value)


def markdown(rows: list[dict], reports: dict[str, dict], window: tuple[float, float] | None) -> str:
    lines = [
        f"# Phase breakdown compare (window {window[0]:g}-{window[1]:g} min)"
        if window
        else "# Phase breakdown compare (whole runs)",
        "",
    ]
    headline = [
        "deployment",
        "pool",
        "gpus",
        "real_gpu_s",
        "idle_gpu_s",
        "prefill_busy_gpu_s",
        "prefill_imbalance_gpu_s",
        "decode_busy_gpu_s",
        "decode_imbalance_gpu_s",
        "mixed_busy_gpu_s",
        "mixed_imbalance_gpu_s",
        "mixed_shared_leaves_gpu_s",
        "closure_error_gpu_s",
    ]
    lines += [
        "## GPU·s in window",
        "",
        "| " + " | ".join(headline) + " |",
        "|" + "---|" * len(headline),
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(key)) for key in headline) + " |")
    lines += ["", "## Tokens and normalized GPU·s", ""]
    norm_keys = [
        "deployment",
        "output_tokens",
        "computed_prefill_tokens",
        "real_per_1m_output_tokens",
        "real_per_1m_prefill_tokens",
    ]
    lines += ["| " + " | ".join(norm_keys) + " |", "|" + "---|" * len(norm_keys)]
    for row in rows:
        if row["pool"] == "cluster":
            lines.append("| " + " | ".join(fmt(row.get(key)) for key in norm_keys) + " |")
    labels = list(reports)
    for class_name in CLASSES:
        totals: dict[str, dict[str, float]] = {}
        for label, report in reports.items():
            for group, value in report["cluster"]["classes"][class_name][
                "kernel_groups_gpu_s"
            ].items():
                totals.setdefault(group, {})[label] = value
        if not totals:
            continue
        ordered = sorted(totals, key=lambda group: -sum(totals[group].values()))
        lines += ["", f"## {class_name} iterations: balanced GPU·s by kernel group", ""]
        lines += ["| kernel group | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        lines.append(
            "| imbalance | "
            + " | ".join(
                fmt(reports[label]["cluster"]["classes"][class_name]["imbalance_gpu_s"])
                for label in labels
            )
            + " |"
        )
        for group in ordered:
            lines.append(
                f"| {group} | "
                + " | ".join(fmt(totals[group].get(label, 0.0)) for label in labels)
                + " |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", help="label=run_dir (run_dir holds raw/)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-start-min", type=float)
    parser.add_argument("--window-end-min", type=float)
    parser.add_argument(
        "--analyze", type=Path, default=REPO_ROOT / "target" / "release" / "analyze"
    )
    args = parser.parse_args(argv)
    if (args.window_start_min is None) != (args.window_end_min is None):
        parser.error("give both --window-start-min and --window-end-min, or neither")
    window = None if args.window_start_min is None else (args.window_start_min, args.window_end_min)
    if not args.analyze.is_file():
        parser.error(
            f"{args.analyze} missing; build it with "
            "`uv run cargo build --release -p analyzer --bin analyze`"
        )
    args.out.mkdir(parents=True, exist_ok=True)

    reports: dict[str, dict] = {}
    payloads: list[tuple[str, dict]] = []
    for spec in args.runs:
        label, _, path = spec.partition("=")
        if not path:
            parser.error(f"run {spec!r} is not label=run_dir")
        work = analyze(args.analyze, label, Path(path), args.out, window)
        report = json.loads((work / "reports" / REPORT).read_text())
        if not report.get("available"):
            print(f"[phase-compare] {label}: unavailable ({report.get('reason')})")
            continue
        reports[label] = report
        payloads.append((label, json.loads((work / "payloads" / PAYLOAD).read_text())))

    rows = [row for label, report in reports.items() for row in pool_rows(label, report)]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "phase_compare.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "phase_compare.md").write_text(markdown(rows, reports, window))
    for name, per_million in (
        ("phase_compare.png", False),
        ("phase_compare_per_1m_output.png", True),
    ):
        draw_breakdown(payloads, args.out / name, per_million_output=per_million)
    for name in (
        "phase_compare.md",
        "phase_compare.csv",
        "phase_compare.png",
        "phase_compare_per_1m_output.png",
    ):
        print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
