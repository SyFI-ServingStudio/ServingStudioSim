"""Analyzer optimality + kernel-limits at the operating points, from this tree.

usage: RUNS=<run root> SNAP=<snapshot root> POOL=8 uv run --no-sync python experiments/m4_prefill/analyze.py \
           [operating_points.csv]

Picks, per (trace, layout) in operating_points.csv (default: results/operating_points.csv), the
saturation C and the 1 s bracket end nearer the interpolation weight. Each run is copied to
SNAP/<run> (inputs are never modified) and analyzed with this tree's analyze binary, cwd = this
tree, VIBESIM_PROFILE_DB = this tree's DB.

Ideal device (methodology v6): one virtual device runs the whole TP1/EP1 model with each kernel's
time divided by N (gpu_time_multiplier 1/N) and is charged N GPUs. The simulator logs the
unscaled single-device times, FLOPs and bytes on a 1-GPU worker, so the snapshot is rewritten to
say what the device is: N GPUs each doing 1/N of every kernel in 1/N of its time.

kernel-limits caps at 1,024 rows; when a run is larger, it is rerun on 9 evenly spaced rows per
worker (bound classes only) in SNAP/<run>_limits.
"""
import csv, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

TREE = Path(__file__).resolve().parents[2]
EXE = TREE / "target/release/analyze"
DB = TREE / "profiling/profile_db"
RUNS = Path(os.environ["RUNS"])
SNAP = Path(os.environ["SNAP"])
POOL = int(os.environ.get("POOL", "8"))


def points(path):
    want = {}
    for r in csv.DictReader(open(path)):
        if r["point"].startswith("TTFT"):
            c = r["c_hi"] if float(r["weight_hi"]) >= .5 else r["c_lo"]
        else:
            c = r["c_lo"]
        want[f"{r['trace']}_{r['layout']}_c{c}"] = None
    return list(want)


def leaf_sample(src, dest):
    raw = dest / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in (src / "raw").iterdir():
        if f.name != "cost_log" and not (raw / f.name).exists():
            (raw / f.name).symlink_to(f)
    (raw / "cost_log").mkdir(exist_ok=True)
    for f in (src / "raw/cost_log").glob("*.parquet"):
        pf = pq.ParquetFile(f)
        n = pf.metadata.num_rows
        ids = sorted(set(round(i * (n - 1) / 8) for i in range(9)))
        pieces, off = [], 0
        for b in pf.iter_batches(batch_size=64):
            kept = [i - off for i in ids if off <= i < off + len(b)]
            if kept:
                pieces.append(b.take(pa.array(kept)))
            off += len(b)
        pq.write_table(pa.Table.from_batches(pieces), raw / "cost_log" / f.name, compression="zstd")
    for f in ("summary.json", "manifest.json", "artifact.meta.json"):
        if (src / f).is_file() and not (dest / f).exists():
            shutil.copy2(src / f, dest / f)


def ideal_device(raw, n):
    for f in sorted((raw / "cost_log").glob("*.parquet")):
        t = pq.read_table(f)
        meta = pq.read_schema(f).metadata
        for name in ("total_time_ms", "energy_j"):
            i = t.schema.get_field_index(name)
            t = t.set_column(i, t.schema.field(name), pc.divide(t[name], float(n)).cast(t.schema.field(name).type))
        for name in ("slot_time_ms", "slot_flops", "slot_bytes", "slot_routing_imbalance_ms"):
            i = t.schema.get_field_index(name)
            if i < 0:
                continue
            col = t[name].combine_chunks()
            vals = pc.divide(col.values, float(n)).cast(col.type.value_type)
            new = pa.ListArray.from_arrays(col.offsets, vals, type=col.type, mask=col.is_null() if col.null_count else None)
            t = t.set_column(i, t.schema.field(name), new)
        pq.write_table(t.replace_schema_metadata(meta), f, compression="zstd")
    m = json.loads((raw / "run_meta.json").read_text())
    assert m["num_gpus"] == 1 and len(m["workers"]) == 1, "ideal device is one 1-GPU worker"
    m["gpus"] = [dict(m["gpus"][0], id=i) for i in range(n)]
    m["workers"][0]["gpu_ids"] = list(range(n))
    m["num_gpus"] = n
    (raw / "run_meta.json").write_text(json.dumps(m, indent=2))
    (raw / "ideal_device.txt").write_text(f"rescaled: N={n}, times/flops/bytes divided by N, worker GPUs set to N\n")


def call(root, subjects, log, env):
    t = time.monotonic()
    with open(log, "w") as f:
        subprocess.run([EXE, "run", root, *subjects], cwd=TREE, stdout=f, stderr=f, env=env, check=True)
    return time.monotonic() - t


def one(rid):
    src, dest = RUNS / rid, SNAP / rid
    if (dest / "timing.json").exists():
        return rid, "skip"
    if not (src / "success").exists():
        return rid, "no run"
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / "raw").exists():
        shutil.copytree(src / "raw", dest / "raw.tmp")
        (dest / "raw.tmp").rename(dest / "raw")
    for f in ("summary.json", "manifest.json", "artifact.meta.json"):
        if (src / f).is_file():
            shutil.copy2(src / f, dest / f)
    # model.work reads the resolved preset from raw/params.json; `simulator run` does not write it.
    params = yaml.safe_load((src / "preset.yaml").read_text())
    (dest / "raw/params.json").write_text(json.dumps(params, indent=2))
    group = next(iter(params["pools"].values()))["groups"][0]
    mult = group["worker"].get("gpu_time_multiplier", 1.0)
    if mult < 1 and not (dest / "raw/ideal_device.txt").exists():
        ideal_device(dest / "raw", round(1 / mult))
    env = dict(os.environ, SERVINGSTUDIO_NO_GPU="1", VIBESIM_PROFILE_DB=str(DB),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="4", TOKIO_WORKER_THREADS="4")
    env.pop("VIRTUAL_ENV", None)
    w = call(dest, ["optimality", "kernel-limits"], dest / "analyze.log", env)
    lim = json.loads((dest / "reports/kernel_limits_report.json").read_text())
    tiny, w2 = dest, 0.0
    if not lim["available"]:
        tiny = SNAP / (rid + "_limits")
        leaf_sample(dest, tiny)
        w2 = call(tiny, ["kernel-limits"], tiny / "limits.log", env)
    (dest / "timing.json").write_text(json.dumps(dict(
        source=str(src), snapshot=str(dest), limits=str(tiny), tree=str(TREE), profile_db=str(DB),
        analyze_wall_s=w, limits_wall_s=w2), indent=2) + "\n")
    print(rid, round(w, 1), round(w2, 1), flush=True)
    return rid, 0


def main():
    ops = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results/operating_points.csv"
    SNAP.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(POOL) as ex:
        res = list(ex.map(one, points(ops)))
    print("ANALYZE_DONE", [r for r in res if r[1] not in (0, "skip")], flush=True)


if __name__ == "__main__":
    main()
