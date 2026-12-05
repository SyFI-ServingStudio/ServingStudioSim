"""Check that simulator pricing from the pricing DB reproduces measured rows on
grid, and name the off_grid mode used past the grid. CPU only.

usage: M4_PRICING_DB=... <runtime_pp>/.venv/bin/python validate.py <out dir>
"""
import json, os, sqlite3, subprocess, sys
from pathlib import Path
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m4_pricing import REPO, routed, profile_db
from export_lanes import RUN_BIN, MSRC

RT = (REPO / "logs/20261204_method/step1/runtime_pp").resolve()
BORROWED_EP1 = Path("/raid/kanzhu/ServingStudio/wt-m4-routing/logs/20261205_0_m4_borrowed_routing/fill/ep1_core/db/mega_moe.db")
# Default: on grid x3, between grid points, past the 8192 bound. M4_VALIDATE_CAP / _ROWS re-run with a raised bound.
CAP = int(os.environ.get("M4_VALIDATE_CAP", "8192"))
ROWS = [int(x) for x in os.environ.get("M4_VALIDATE_ROWS", "512,4096,8192,5000,12000").split(",")]
OFF_GRID = {"mega_moe": "Cache (default; 1-D linear)", "mega_gate": "Cache (default)", "single_gemm": "Cache (default)"}


def main(out):
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((MSRC / "ideal/work/probe0/config.json").read_text())
    (arch,) = cfg["arch"].values()
    routed(arch)["model_config"] = str(RT / "model/config/minimax_m4.json")
    arch["max_batch_tokens"] = CAP
    (out / "cases.json").write_text(json.dumps([{"groups": [{"prefill_chunk_pairs": [[0, n]]}]} for n in ROWS]))
    cfg.update(log_dir=str(out / "run"), cases_file=str(out / "cases.json"))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    db = profile_db(RT)
    env = dict(os.environ, VIBESIM_PROFILE_DB=db, VIBESIM_COLLECT_EXPORT=str(out / "missing.json"))
    with (out / "predict.log").open("w") as f:
        rc = subprocess.run([str(RT / ".venv/bin/python"), "-c", RUN_BIN, str(RT), str(RT / "target/release/simulator"),
                             "timing-predict", str(out / "config.json")], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    assert rc == 0, out / "predict.log"
    raw = out / "run/raw"
    sec = json.loads(next((raw / "cost_manifest").glob("*.json")).read_text())["sections"][0]
    table = pq.read_table(next((raw / "cost_log").glob("*.parquet")), columns=["slot_time_ms", "slot_coverage", "slot_input"]).to_pylist()
    con = {k: sqlite3.connect(f"file:{db}/{k}.db?mode=ro", uri=True) for k in OFF_GRID}
    moe = sqlite3.connect(f"file:{BORROWED_EP1}?mode=ro", uri=True)
    lines = []
    for n, case in zip(ROWS, table):
        seen = set()
        for i, slot in enumerate(sec["slots"]):
            k = slot["kind"]
            if k not in OFF_GRID or slot_key(slot) in seen:
                continue
            seen.add(slot_key(slot))
            inp = json.loads(case["slot_input"][i]) if case["slot_input"][i] else {}
            q = inp.get("num_tokens", inp.get("m"))
            ms, flags = case["slot_time_ms"][i], case["slot_coverage"][i]
            kc = {a: (v.get("value") if isinstance(v, dict) and "value" in v else v) for a, v in slot["kernel_config"].items()}
            if k == "mega_moe":
                row = moe.execute("select time_ms from mega_moe where ep_size=1 and num_tokens=? and is_outlier=0", (q,)).fetchall()
            elif k == "mega_gate":
                row = con[k].execute("select time_ms from mega_gate where num_tokens=? and hidden_size=? and num_experts=? and is_outlier=0 and backend=? and gpu_name='NVIDIA B200'",
                                     (q, kc["hidden_size"], kc["num_experts"], kc["backends"][0])).fetchall()
            else:
                row = con[k].execute("select time_ms from single_gemm where m=? and n=? and k=? and is_outlier=0 and backend=? and gpu_name='NVIDIA B200'",
                                     (q, kc["n"], kc["k"], kc["backends"][0])).fetchall()
            measured = row[0][0] if len(row) == 1 else None
            lines.append(dict(cap=CAP, rows=n, kind=k, slot=slot["name"], query=q, sim_ms=round(ms, 6), measured_ms=measured,
                              delta_pct=None if measured is None else round(100 * (ms / measured - 1), 4),
                              extrapolated=bool(flags & 1), off_grid_mode=OFF_GRID[k] if flags & 1 else "on grid"))
    (out / "validation.json").write_text(json.dumps(lines, indent=1))
    for l in lines:
        print(l)


def slot_key(slot):
    return (slot["kind"], json.dumps(slot["kernel_config"], sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
