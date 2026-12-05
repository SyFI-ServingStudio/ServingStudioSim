"""Run one study preset on a frozen runtime's stock simulator and on its patched
copy (runtime_pricing.patch), both against the same pricing DB, and check that
the patch changes no priced time: summary.json equal apart from wall-clock
fields, cost_log equal on every shared column. Columns only the patched run has
(slot_routing_imbalance_ms) are listed.

usage: M4_PRICING_DB=... python smoke_identity.py <patched runtime> <stock runtime> <preset> <out dir> [run|timing-predict]
"""
import json, os, subprocess, sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m4_pricing import profile_db

WALL = {"realtime_x", "wall_s", "wall_ms", "sim_speed", "wall_clock_s", "speedup", "started_at", "finished_at", "log_dir"}


def run(runtime, preset, out, mode):
    runtime = Path(runtime).absolute()
    sys.path.insert(0, str(runtime))
    from launcher.exec import _build_subprocess_env
    env = _build_subprocess_env()
    env["PYTHONPATH"] = str(runtime) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(SERVINGSTUDIO_NO_GPU="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1",
               TOKIO_WORKER_THREADS="1", VIBESIM_PROFILE_DB=profile_db(PATCHED))
    out.mkdir(parents=True, exist_ok=True)
    text = Path(preset).read_text()
    if mode == "run":
        cfg = yaml.safe_load(text); cfg["io"]["log_dir"] = str(out)
        cfgp = out / "preset.yaml"; cfgp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    else:
        cfg = json.loads(text); cfg["log_dir"] = str(out)
        cfgp = out / "config.json"; cfgp.write_text(json.dumps(cfg))
    with (out / "stdout.log").open("w") as log:
        rc = subprocess.run([str(runtime / "target/release/simulator"), mode, str(cfgp)], cwd=runtime, env=env,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    assert rc == 0, (runtime, rc, out / "stdout.log")


def tables(folder):
    return {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*.parquet")) if "cost_log" in p.parts}


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k not in WALL}
    if isinstance(d, list):
        return [strip(v) for v in d]
    return d


if __name__ == "__main__":
    PATCHED, stock, preset, out = sys.argv[1:5]
    PATCHED = str(Path(PATCHED).absolute())
    mode = sys.argv[5] if len(sys.argv) > 5 else "run"
    out = Path(out).resolve()
    a, b = out / "stock", out / "patched"
    for runtime, folder in ((stock, a), (PATCHED, b)):
        if not (folder / "summary.json").exists():  # a finished run is compared, not rerun
            run(runtime, preset, folder, mode)
    result = dict(preset=preset, mode=mode, db=profile_db(PATCHED))
    sa, sb = a / "summary.json", b / "summary.json"
    if sa.exists():
        ja, jb = strip(json.loads(sa.read_text())), strip(json.loads(sb.read_text()))
        result["summary_equal"] = ja == jb
        if ja != jb:
            result["summary_diff"] = {k: (ja.get(k), jb.get(k)) for k in set(ja) | set(jb) if ja.get(k) != jb.get(k)}
    ta, tb = tables(a), tables(b)
    result["cost_log_files"] = len(ta)
    assert set(ta) == set(tb), (set(ta) ^ set(tb))
    new_cols, diff_cols, rows = set(), set(), 0
    for name in ta:
        x, y = pq.read_table(ta[name]), pq.read_table(tb[name])
        new_cols |= set(y.column_names) - set(x.column_names)
        gone = set(x.column_names) - set(y.column_names)
        assert not gone, (name, gone)
        rows += x.num_rows
        for c in x.column_names:
            if not x.column(c).equals(y.column(c)):
                diff_cols.add(c)
    result.update(cost_log_rows=rows, cost_log_equal_shared=not diff_cols, differing=sorted(diff_cols), new_columns=sorted(new_cols))
    imb = [tb[n] for n in tb]
    if "slot_routing_imbalance_ms" in new_cols:
        def flat(v):
            return [y for x in v for y in flat(x)] if isinstance(v, list) else ([] if v is None else [v])
        vals = [y for n in imb for v in pq.read_table(n, columns=["slot_routing_imbalance_ms"]).column(0).to_pylist() for y in flat(v)]
        result["imbalance_ms_sum"] = sum(vals); result["imbalance_nonzero"] = sum(v > 0 for v in vals)
    (out / "identity.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
