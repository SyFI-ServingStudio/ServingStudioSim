"""Measure the part of the original node-idle interval overlapping tier reads."""

import json

import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
from predict import STEP1, WORK

LO, HI = 3600000.0, 10800000.0


def union(intervals):
    a = np.vstack(intervals)
    a = a[np.argsort(a[:, 0])]
    a = np.clip(a, LO, HI)
    return np.maximum(
        0.0, a[:, 1] - np.maximum(a[:, 0], np.r_[-np.inf, np.maximum.accumulate(a[:, 1])[:-1]])
    ).sum()


def read_only_ms(raw):
    spans = []
    for p in (raw / "cost_log").glob("*.parquet"):
        a = pq.read_table(p, columns=["wall_start_ms", "total_time_ms"])
        start = a[0].to_numpy()
        spans.append(np.column_stack((start, start + a[1].to_numpy())))
    if (raw / "gpu_cluster.parquet").exists():
        net = pq.read_table(
            raw / "gpu_cluster.parquet",
            columns=["net_start_ms", "net_end_ms"],
            filters=[("kind", "=", "pp_activation")],
        )
        spans.append(np.column_stack([x.to_numpy() for x in net.columns]))
    active = union(spans)
    for path in (raw / "prefix_cache_event").glob("*.parquet"):
        a = pq.read_table(
            path,
            columns=["partition_id", "tier", "sequence", "time_ms", "ready_ms"],
            filters=[("reason", "=", "read")],
        )
        if not a.num_rows:
            continue
        for part in a["partition_id"].unique().to_pylist():
            for tier in ("dram", "ssd"):
                ev = a.filter(pc.and_(pc.equal(a["tier"], tier), pc.equal(a["partition_id"], part))).sort_by(
                    "sequence"
                )
                if not ev.num_rows:
                    continue
                end = ev["ready_ms"].to_numpy()
                start = np.maximum(ev["time_ms"].to_numpy(), np.r_[0, end[:-1]])
                assert np.all(end >= start - 1e-5)
                spans.append(np.column_stack((start, end)))
    return max(0, union(spans) - active)


def exposed_read_ms(name):
    path = WORK / "read_ms" / name / "read_ms.json"
    run = STEP1 / "runs_verified" / name
    assert (run / "success").exists(), run
    raw = run / "raw"
    files = [
        *sorted((raw / "cost_log").glob("*.parquet")),
        *sorted((raw / "prefix_cache_event").glob("*.parquet")),
    ]
    if (raw / "gpu_cluster.parquet").exists():
        files.append(raw / "gpu_cluster.parquet")
    stamps = [[str(f.relative_to(raw)), f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    if path.exists():
        doc = json.loads(path.read_text())
        if isinstance(doc, dict) and doc["source"] == stamps:
            return doc["ms"]
    ms = read_only_ms(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(source=stamps, ms=ms)))
    return ms
