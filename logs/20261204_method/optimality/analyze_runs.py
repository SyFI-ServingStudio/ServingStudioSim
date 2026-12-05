"""Run both Analyzer policies on immutable inputs, then publish new reports to stable runs."""

import csv
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
METHOD = OUT.parent
SCALE = ROOT.parent / "wt-m4-scale"
EP = SCALE / "logs/20261204_scale"
# Outside every checkout so Analyzer resolves assets against its owning cwd.
SCRATCH = Path("/scratch/kanzhu/m4_method_optimality_20261205")
WORK = OUT / "work"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def selected():
    d = METHOD / "step2"
    for name in [
        "owner_g8_full_k8_c64",
        "owner_g4_full_k8_c80",
        "owner_g4_full_k8_c64",
        "tp8_full_k8_c4",
        "dp8_fit_k8_c128",
        "dp8_fit_k8_c16",
    ]:
        yield d / "runs/agentx" / name, ROOT, "decode"
    yield d / "reserve_runs/v31/owner_g8_full_k8_c72", ROOT, "decode"
    for row in read(METHOD / "ideal/selection.csv"):
        if (row["stage"], row["trace"]) != ("prefill", "agentx"):
            continue
        layouts = (
            ("dp8", "pp8", "owner_g4", "owner_g8", "cp1", "tp8")
            if row["point"] == "saturation"
            else ("pp8", "cp1")
        )
        if row["layout"] in layouts:
            for name in dict.fromkeys([row["run_lo"], row["run_hi"]]):
                yield METHOD / "step1/runs_verified" / name, ROOT, "prefill"
    points = read(EP / "points.csv")
    dp = next(
        r
        for r in read(EP / "at100.csv")
        if (r["trace"], r["layout"], r["k"], r["ep"]) == ("agentx", "dp8", "8", "64")
    )
    cs = [dp["c_fast"], dp["c_slow"]] if dp["reach"] == "bracket" else [dp["best_ge100_c"]]
    for layout, c in [("owner_g8", "1024"), ("owner_g8", "1536"), *(("dp8", x) for x in cs)]:
        row = next(
            r
            for r in points
            if (r["trace"], r["layout"], r["k"], r["ep"], r["cohort"], r["concurrency"])
            == ("agentx", layout, "8", "64", "full", c)
        )
        yield EP / row["raw_family"] / "agentx" / f"{layout}_ep64_full_k8_c{c}", SCALE, "EP64"


def run_id(path, stage):
    return f"{stage}_{path.parent.name}_{path.name}"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def raw_stamp(path):
    return [
        (str(f.relative_to(path)), f.stat().st_size, f.stat().st_mtime_ns)
        for f in sorted(path.rglob("*"))
        if f.is_file() and f.name not in {"kernel_grid_peaks.json", "achievable_peaks.json"}
    ]


def live(path):
    needles = [str(path).encode(), str((path / "raw").resolve()).encode()]
    for cmd in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmd.read_bytes().split(b"\0")
        except OSError:
            continue
        if (
            args
            and args[0].endswith(b"simulator")
            and b"run" in args
            and any(n + b"/" in arg for n in needles for arg in args)
        ):
            return True
    return False


def leaf_sample(src, dest):
    """Evenly spaced physical rows per worker; preserve whole logged rows and manifest order."""
    raw = dest / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in (src / "raw").iterdir():
        if f.name not in ("cost_log",) and not (raw / f.name).exists():
            (raw / f.name).symlink_to(f)
    (raw / "cost_log").mkdir(exist_ok=True)
    for f in (src / "raw/cost_log").glob("*.parquet"):
        pf = pq.ParquetFile(f)
        n = pf.metadata.num_rows
        ids = sorted(set(round(i * (n - 1) / 8) for i in range(9)))
        pieces = []
        offset = 0
        for batch in pf.iter_batches(batch_size=64):
            kept = [i - offset for i in ids if offset <= i < offset + len(batch)]
            if kept:
                pieces.append(batch.take(pa.array(kept)))
            offset += len(batch)
        pq.write_table(pa.Table.from_batches(pieces), raw / "cost_log" / f.name, compression="zstd")


def analyze(item):
    path, tree, stage = item
    rid = run_id(path, stage)
    dest = SCRATCH / rid
    records = WORK / rid
    records.mkdir(exist_ok=True, parents=True)
    if (records / "timing.json").exists():
        return
    assert (path / "summary.json").is_file(), path
    before = raw_stamp(path / "raw")
    stable = not live(path)
    dest.mkdir(exist_ok=True, parents=True)
    raw = dest / "raw"
    if not raw.exists():
        shutil.copytree(path / "raw", raw)
    assert raw_stamp(raw) == before, f"input changed or stale snapshot: {path}"
    for f in ["artifact.meta.json", "manifest.json", "summary.json"]:
        if (path / f).is_file():
            shutil.copy2(path / f, dest / f)
    binary = tree / "target/release/analyze"

    def call(root, subjects, log):
        with (records / log).open("w") as f:
            start = time.monotonic()
            subprocess.run(
                [binary, "run", root, *subjects], cwd=tree, stdout=f, stderr=f, check=True
            )
            return time.monotonic() - start

    print("start", rid, flush=True)
    wall = call(dest, ["optimality", "kernel-limits"], "analyze.log")
    report = json.loads((dest / "reports/optimality_report.json").read_text())
    assert report["available"], report
    limits = json.loads((dest / "reports/kernel_limits_report.json").read_text())
    assert report["meta"]["gpu_spec_matched"] and report["meta"]["gpu_counts_available"]
    if not limits["available"]:
        tiny = SCRATCH / (rid + "_limits")
        leaf_sample(dest, tiny)
        extra = call(tiny, ["kernel-limits"], "sample.log")
    else:
        tiny = dest
        extra = 0
    assert json.loads((tiny / "reports/kernel_limits_report.json").read_text())["available"]
    # Leave previous producers' files alone. Install only newly generated subject outputs.
    stable = stable and not live(path) and raw_stamp(path / "raw") == before
    if stable:
        for group in ["reports", "payloads"]:
            (path / group).mkdir(exist_ok=True)
            for f in (dest / group).glob("*.json"):
                out = path / group / f.name
                if not out.exists():
                    shutil.copy2(f, out)
    dump(
        records / "timing.json",
        dict(
            source=str(path),
            snapshot=str(dest),
            limits=str(tiny),
            source_reports_published=stable,
            analyzer_wall_s=wall,
            limits_sample_wall_s=extra,
            input_files=before,
        ),
    )
    print("done", rid, round(wall, 2), report["meta"]["peaks_source"], flush=True)


def main():
    os.environ["SERVINGSTUDIO_NO_GPU"] = "1"
    jobs = list(selected())
    jobs.sort(key=lambda item: -sum(f.stat().st_size for f in (item[0] / "raw/cost_log").glob("*")))
    pending = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        while jobs or pending:
            free_kb = int(
                next(
                    x
                    for x in Path("/proc/meminfo").read_text().splitlines()
                    if x.startswith("MemFree:")
                ).split()[1]
            )
            if jobs and free_kb > 220 * 1024**2 and len(pending) < 4:
                # Start each tree only when both binary dependencies are available.
                i = next(
                    (
                        i
                        for i, (_, t, _) in enumerate(jobs)
                        if all(
                            (t / "target/release" / b).exists() for b in ("analyze", "simulator")
                        )
                    ),
                    None,
                )
                if i is not None:
                    pending.append(pool.submit(analyze, jobs.pop(i)))
                    time.sleep(1)
                    continue
            if pending:
                done, rest = wait(pending, timeout=4, return_when=FIRST_COMPLETED)
                pending = list(rest)
                for job in done:
                    job.result()
            else:
                time.sleep(3)


if __name__ == "__main__":
    main()
