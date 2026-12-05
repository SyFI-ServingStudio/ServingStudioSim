"""Freeze the source table and consumed file metadata; verify the published EP1 graph measurements."""

from collections import Counter
import datetime
import json
import math
import statistics
import subprocess
from common import *


def roof():
    rows = []
    for r in records(OLD / "ep1_moe_measured.csv"):
        ms = float(r["time_ms"])
        rows.append(
            dict(
                rows=int(r["num_tokens"]),
                ms=ms,
                tflops=float(r["tflops"]),
                compute_ms=ms * float(r["tflops"]) / 4160,
                memory_ms=ms * float(r["memory_bandwidth_gbps"]) / 7580,
                source="8eaab6c6 · EP1 冷 L2 CUPTI",
            )
        )
    if (HERE / "ep1_moe_large.csv").exists():
        for r in records(HERE / "ep1_moe_large.csv"):
            ms = float(r["time_ms"])
            counts = json.loads(r["per_slot_rows"])
            assert (
                len(counts) == 384
                and sum(counts) == 4 * int(r["num_tokens"])
                and r["ep_size"] == "1"
            )
            assert 0 < float(r["min_ms"]) <= ms <= float(r["max_ms"]) and int(r["repetitions"]) >= 3
            samples = [
                x for x in records(HERE / "moe_large_samples.csv") if x["rows"] == r["num_tokens"]
            ]
            times = [float(x["ms"]) for x in samples]
            assert len(times) == int(r["repetitions"]) and statistics.median(times) == ms
            assert min(times) == float(r["min_ms"]) and max(times) == float(r["max_ms"])
            rows.append(
                dict(
                    rows=int(r["num_tokens"]),
                    ms=ms,
                    tflops=float(r["tflops"]),
                    compute_ms=ms * float(r["tflops"]) / 4160,
                    memory_ms=ms * float(r["memory_bandwidth_gbps"]) / 7580,
                    source=r["profiler_stamp"],
                )
            )
    write(HERE / "moe_roof.csv", sorted(rows, key=lambda r: r["rows"]))


def provenance():
    data = []

    def add(p, role, tag):
        stat = p.stat()
        data.append(
            dict(
                run=tag,
                role=role,
                file=str(p.resolve()),
                mtime_utc=datetime.datetime.fromtimestamp(
                    stat.st_mtime, datetime.timezone.utc
                ).isoformat(),
                bytes=stat.st_size,
                sha256=sha(p),
            )
        )

    points = SOURCE / "points.csv"
    with points.open("rb") as f:
        data_bytes = f.read()
        stat = os.fstat(f.fileno())
    snap = HERE / "source_points.csv"
    snap.write_bytes(data_bytes)
    data.append(
        dict(
            run="",
            role="上游发布坐标",
            file=str(points),
            mtime_utc=datetime.datetime.fromtimestamp(
                stat.st_mtime, datetime.timezone.utc
            ).isoformat(),
            bytes=stat.st_size,
            sha256=sha(snap),
        )
    )
    for p in (
        SOURCE / "busiest_curves.csv",
        SOURCE / "capacity.csv",
        OLD / "blocks.csv",
        OLD / "ep1_moe_measured.csv",
        ROOT / "gpu/spec.json",
    ):
        add(p, "输入表", "")
    kinds = set()
    seen = set()
    for r in records(snap):
        if r["ep"] != "64":
            continue
        pp = path_for(r)
        src = runpath(r)
        if not (pp / "verified.json").exists():
            continue
        tag = str(src.relative_to(SOURCE))
        assert tag not in seen
        seen.add(tag)
        assert json.loads((pp / "verified.json").read_text())["source_sha256"] == sha(
            src / "metrics.json"
        )
        for file, role in [
            (src / "metrics.json", "实际输出与坐标"),
            (src / "summary.json", "完整运行核对"),
            (pp / "inputs.zst", "合并批重放输入"),
            (pp / "verified.json", "重放核对记录"),
            (src / "raw/run_config.yaml", "调度与负载"),
            (next((src / "raw/cost_manifest").glob("*.json")), "实际成本树"),
            (next((src / "raw/cost_log").glob("*.parquet")), "实际步序核对"),
        ]:
            add(file, role, tag)
        manifest = pp / "price1/manifest.json"
        if manifest.exists():
            kinds.update(
                s["kind"] for s in json.loads(manifest.read_text())["sections"][0]["slots"]
            )
    for p in (
        HERE / "ep1_moe_large.csv",
        HERE / "attention_measurements.csv",
        HERE / "index_measurements.csv",
        HERE / "gemm_measurements.csv",
        HERE / "draft_measurements.csv",
    ):
        if p.exists():
            add(p, "单卡补充实测", "EP1")
    for p in (WORK / "observer/target/release/simulator", WORK / "pricer/target/release/simulator"):
        if p.is_file():
            add(p, "归约程序", p.parents[2].name)
    for p in (OLD / "work/db").glob("*.db"):
        if p.stem in kinds:
            add(p, "单卡定价 DB", "EP1")
    write(HERE / "sources.csv", data)


if __name__ == "__main__":
    roof()
    provenance()
