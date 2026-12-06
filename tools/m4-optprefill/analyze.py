"""Run Analyzer optimality (both batch policies) + kernel-limits on finished prefill runs.

usage: RUNS=<run root> SNAP=<snapshot root> TAG=<label> .venv/bin/python analyze.py [filter...]

Pass 1 (cwd = the frozen runtime that produced the run, VIBESIM_PROFILE_DB = the run's own DB):
  writes raw/kernel_grid_peaks.json (R3, from that simulator's kernel-query on that DB) and
  raw/achievable_peaks.json (R4b). Its reports are discarded.
Pass 2 (cwd = wt-m4-optprefill = m4-pricing analyzer + m4-work model.work and location maps):
  reads the two cached sidecars, gpu/spec.json, and labels model.work for R6/R7.
Snapshots live outside every checkout (as the 20261204 method lane did) so each pass's
assets resolve from its cwd. Inputs are copied, never modified.
"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TREE = Path("/raid/kanzhu/ServingStudio/wt-m4-optprefill")
BIN = TREE / "target/release/analyze"
RUNS = Path(os.environ["RUNS"])
SNAP = Path(os.environ["SNAP"])
POOL = int(os.environ.get("POOL", "4"))


def leaf_sample(src, dest):
    """kernel-limits caps at 1,024 rows: 9 evenly spaced physical rows per worker (bound classes only)."""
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


def binary(runtime):
    """analyze beside the producing runtime's simulator: kernel compute dtypes (R5) come from the
    simulator found next to analyze when the cwd checkout has none (wt-m4-optprefill builds none)."""
    d = SNAP.parent / "bin" / Path(runtime).name
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "analyze").exists():
        shutil.copy2(BIN, d / "analyze")
        (d / "simulator").symlink_to(Path(runtime) / "target/release/simulator")
    return d / "analyze"


def exact_prefill_geometry(raw):
    """The frozen step-1 runtimes predate per-request decode_kv_lens logging, so Analyzer sends no
    request_geometry and the MSA2 labeler (not affine in the summed pairs) refuses the run.
    In these prefill-only runs every logged group has decode_request_count == 0, so the per-request
    geometry is fully recovered from prefill_prefix_lens/prefill_append_lens: decode_kv_lens = [].
    Rewrites the snapshot's cost_log only; refuses if any group has decode requests."""
    import pyarrow.compute as pc
    n = 0
    for f in sorted((raw / "cost_log").glob("*.parquet")):
        t = pq.read_table(f)
        meta = pq.read_schema(f).metadata
        col = t.column("groups").combine_chunks()
        flat = col.values
        assert pc.sum(pc.greater(flat.field("decode_request_count"), 0)).as_py() in (0, None), f
        kv_type = flat.type.field("decode_kv_lens").type
        empty = pa.ListArray.from_arrays(pa.array([0] * (len(flat) + 1), pa.int32()), pa.array([], kv_type.value_type), type=kv_type)
        fields = [flat.field(i) if flat.type.field(i).name != "decode_kv_lens" else empty
                  for i in range(flat.type.num_fields)]
        new_flat = pa.StructArray.from_arrays(fields, fields=list(flat.type))
        new_col = pa.ListArray.from_arrays(col.offsets, new_flat, type=col.type)
        t = t.set_column(t.schema.get_field_index("groups"), t.schema.field("groups"), new_col)
        pq.write_table(t.replace_schema_metadata(meta), f, compression="zstd")
        n += len(flat)
    return n


def pp_stage_labels(raw, pp_size, layers=68, dense=4):
    """The frozen runtime_pp labels a stage root `stage_<i>` (child of an unlabeled root). Analyzer's
    pipeline.rs needs the root label `... pipeline stage <i> of <N> ... [layers <s>..<e>...` (the
    label m4-work 27e82942 gave pp.rs). Rewrites the snapshot manifests with the same partition
    runtime_pp's Pipeline::new builds: 68 layers split 9,9,9,9,8,8,8,8; first 4 dense."""
    start, bounds = 0, []
    for i in range(pp_size):
        n = layers // pp_size + (i < layers % pp_size)
        bounds.append((start, start + n)); start += n
    for p in sorted((raw / "cost_manifest").glob("*.json")):
        m = json.loads(p.read_text())
        for s in m["sections"]:
            lab = s["node_labels"]
            idx = next(int(x.split("_")[1]) for x in lab if isinstance(x, str) and x.startswith("stage_"))
            a, b = bounds[idx]
            d = max(0, min(b, dense) - min(a, dense))
            lab[0] = (f"minimax_m4 pipeline stage {idx} of {pp_size} (MinimaxM4PpStage) "
                      f"[layers {a}..{b}: {d} dense + {b - a - d} MoE]")
        p.write_text(json.dumps(m))


def call(cwd, root, subjects, log, env, exe):
    t = time.monotonic()
    with open(log, "w") as f:
        subprocess.run([exe, "run", root, *subjects], cwd=cwd, stdout=f, stderr=f, env=env, check=True)
    return time.monotonic() - t


def one(src):
    rid = f"{src.parent.name}_{src.name}"
    dest = SNAP / rid
    if (dest / "timing.json").exists():
        return rid, "skip"
    runtime, db = (src / "runtime.txt").read_text().split()
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / "raw").exists():
        shutil.copytree(src / "raw", dest / "raw.tmp")
        groups = exact_prefill_geometry(dest / "raw.tmp")
        (dest / "raw.tmp" / "geometry_recovered.txt").write_text(f"{groups} groups: decode_kv_lens=[]\n")
        (dest / "raw.tmp").rename(dest / "raw")
    for f in ("summary.json", "manifest.json", "artifact.meta.json"):
        if (src / f).is_file():
            shutil.copy2(src / f, dest / f)
    # model.work reads the launcher's raw/params.json (the resolved preset); `simulator run`
    # does not write it, so record the run's own preset there.
    import yaml
    preset = src / "preset.yaml"
    if not preset.exists():
        preset = Path(f"/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261204_method/step1/presets_verified/{src.parent.name}_{src.name}.yaml")
    (dest / "raw/params.json").write_text(json.dumps(yaml.safe_load(preset.read_text()), indent=2))
    params = json.loads((dest / "raw/params.json").read_text())
    pool = next(iter(params["pools"].values()))["groups"][0]["arch"]
    if pool["type"] == "minimax_m4_pp" and pool.get("pp_size", 1) > 1:
        pp_stage_labels(dest / "raw", pool["pp_size"])
    exe = binary(runtime)
    env = dict(os.environ, SERVINGSTUDIO_NO_GPU="1", VIBESIM_PROFILE_DB=db,
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="4", TOKIO_WORKER_THREADS="4")
    env.pop("VIRTUAL_ENV", None)
    w1 = call(runtime, dest, ["optimality"], dest / "pass1.log", env, exe)
    for d in ("reports", "payloads"):
        if (dest / d).exists():
            (dest / d).rename(dest / f"{d}_pass1")
    w2 = call(TREE, dest, ["optimality", "kernel-limits"], dest / "pass2.log", env, exe)
    lim = json.loads((dest / "reports/kernel_limits_report.json").read_text())
    tiny, w3 = dest, 0.0
    if not lim["available"]:
        tiny = SNAP / (rid + "_limits")
        leaf_sample(dest, tiny)
        w3 = call(TREE, tiny, ["kernel-limits"], tiny / "limits.log", env, exe)
    (dest / "timing.json").write_text(json.dumps(dict(
        source=str(src), snapshot=str(dest), limits=str(tiny), runtime=runtime, profile_db=db,
        pass1_wall_s=w1, pass2_wall_s=w2, limits_wall_s=w3), indent=2) + "\n")
    rep = json.loads((dest / "reports/optimality_report.json").read_text())
    print(rid, round(w1, 1), round(w2, 1), rep["meta"].get("peaks_source"), flush=True)
    return rid, 0


def main():
    srcs = sorted(p.parent for p in RUNS.glob("*/*/success"))
    if sys.argv[1:]:
        srcs = [s for s in srcs if any(k in str(s) for k in sys.argv[1:])]
    with ThreadPoolExecutor(POOL) as ex:
        res = list(ex.map(one, srcs))
    print("ANALYZE_DONE", res, flush=True)


if __name__ == "__main__":
    main()
