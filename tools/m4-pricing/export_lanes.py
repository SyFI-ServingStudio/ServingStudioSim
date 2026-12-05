"""Export the profile-DB specs each M4 pricing lane's runs need (borrowed routing,
pricing DB per runtime), measuring nothing. Writes one standard `profiling fill`
work list per config under <out>/<lane>/ and a per-lane count table.

usage: M4_PRICING_DB=... python export_lanes.py <out dir> [lane ...]
"""
import copy, csv, glob, json, os, subprocess, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m4_pricing import REPO, routed, profile_db

M = REPO / "logs/20261204_method"
# Untracked study inputs (presets, probes, reference configs) stay in the study tree.
MSRC = Path(os.environ.get("M4_STUDY_TREE", "/raid/kanzhu/ServingStudio/wt-m4-method")) / "logs/20261204_method"
S1, S2 = M / "step1", M / "step2"
SCALE = REPO / "logs/20261204_scale"

RUN_BIN = """
import os,sys,subprocess
rt=sys.argv[1];sys.path.insert(0,rt)
from launcher.exec import _build_subprocess_env
env=_build_subprocess_env();env['PYTHONPATH']=rt+os.pathsep+env.get('PYTHONPATH','')
env.update(SERVINGSTUDIO_NO_GPU='1',RAYON_NUM_THREADS='4',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
           VIBESIM_PROFILE_DB=os.environ['VIBESIM_PROFILE_DB'],VIBESIM_COLLECT_EXPORT=os.environ['VIBESIM_COLLECT_EXPORT'])
sys.exit(subprocess.run(sys.argv[2:],cwd=rt,env=env).returncode)
"""


def predict_job(lane, name, runtime, cfg, binary=None):
    return dict(lane=lane, name=name, runtime=Path(runtime), mode="predict", cfg=cfg, binary=binary)


def preset_job(lane, name, runtime, cfg, binary=None):
    return dict(lane=lane, name=name, runtime=Path(runtime), mode="preset", cfg=cfg, binary=binary)


def arch_of(cfg):
    return [g["arch"] for pool in cfg["pools"].values() for g in pool["groups"]]


def lanes():
    jobs = []
    # step1 ideal (prefill virtual EP1 device, 65,536-row node budget)
    for t, c in (("agentx", 512), ("v31", 1152)):
        p = MSRC / "step1/presets_verified" / f"ideal_{t}_virtual_c{c}.yaml"
        if p.exists():
            cfg = yaml.safe_load(p.read_text())
            for a in arch_of(cfg): routed(a)
            jobs.append(preset_job("step1_ideal", p.stem, S1 / "runtime_pp", cfg))
    native = json.loads((MSRC / "step1/ideal_reference/native.json").read_text())
    for a in native["arch"].values(): routed(a)
    native["cases_file"] = str(MSRC / "step1/ideal_reference/cases.json")
    jobs.append(predict_job("step1_ideal", "packed_native", S1 / "runtime_pp", native))
    # step1 wide (owner EP / projection grids, 16K-32K budgets) on runtime_wide
    for p in sorted((MSRC / "step1/wide_reference").glob("*/predict.json")):
        cfg = json.loads(p.read_text())
        for a in cfg["arch"].values(): routed(a)
        jobs.append(predict_job("step1_wide", p.parent.name, S1 / "runtime_wide", cfg))
    # decode ideal (one B200, tp_size 1) and EP64 ideal (one B200, replay batch)
    for k in (0, 8):
        probe = json.loads((MSRC / f"ideal/work/probe{k}/config.json").read_text())
        for lane, cap in (("ideal_decode", 8192), ("ideal64", {0: 2778, 8: 73364}[k])):
            cfg = copy.deepcopy(probe)
            (a,) = cfg["arch"].values()
            routed(a)["max_batch_tokens"] = max(8192, cap)
            a["model_config"] = str(S1 / "runtime_pp/model/config/minimax_m4.json")
            cfg["cases_file"] = str(HERE / "one_decode_case.json")
            jobs.append(predict_job(lane, f"k{k}_cap{a['max_batch_tokens']}", S1 / "runtime_pp", cfg))
    # NVL72 scale: D side in this tree, P side on the rig-patched step-1 runtime
    sys.path.insert(0, str(SCALE))
    from prepare import make, TPL
    for ep in (16, 32, 64):
        for layout in TPL:
            for k in (8, 0):
                _, p = make("agentx", layout, ep, k, 64, family="pricing_export", duration=60000)
                jobs.append(preset_job("scale_decode", p.stem, REPO, yaml.safe_load(p.read_text())))
    import prefill as scale_prefill
    for ep in (16, 32, 64):
        for layout in TPL:
            _, p = scale_prefill.task("agentx", layout, ep, 64, family="pricing_export_prefill")
            jobs.append(preset_job("scale_prefill", p.stem, S1 / "runtime", yaml.safe_load(p.read_text())))
    # step1 main grid: every run_manifest coordinate, one job per distinct
    # (runtime, arch blocks, batch budget); presets as replay_manifest.py writes them
    sys.path.insert(0, str(S1))
    import wave
    from ideal import preset as ideal_preset
    for t in ("agentx", "v31"):  # the ideal presets start from these
        wave.make(t, "pp8", 128, "production", M / "step0" / ("agentx_long.csv" if t == "agentx" else "v31.csv"), 10800000)
    seen = set()
    for row in csv.DictReader((S1 / "run_manifest.csv").open()):
        t, v, layout = row["trace"], row["campaign"], row["layout"]
        if layout == "virtual":
            folder, p = ideal_preset(t, int(row["concurrency"]), v, int(float(row["duration_ms"])))
        else:
            src = M / "step0" / (("agentx.csv" if v == "main" else "agentx_long.csv") if t == "agentx" else "v31.csv")
            folder, p = wave.make(t, layout, int(row["concurrency"]), v, src, int(float(row["duration_ms"])))
        budget = int(v.split("_")[1]) if v.startswith("fixed_") else 0
        runtime = wave.runtime_for(folder.name.split("_", 1)[1].rsplit("_c", 1)[0], budget)
        cfg = yaml.safe_load(p.read_text())
        key = (str(runtime), json.dumps([(g["arch"], g["worker"].get("max_batch_tokens"))
                                         for pool in cfg["pools"].values() for g in pool["groups"]], sort_keys=True))
        if key in seen: continue
        seen.add(key)
        jobs.append(preset_job("step1_main", f"{v}_{folder.name}", runtime, cfg))
    # step2: every preset prepare.py writes (the sweep varies only the load)
    # (the launcher-resolved config of each preset's c1 run, with borrowed routing)
    for p in sorted((S2 / "presets").glob("*.yaml")):
        trace, rest = p.stem.split("_", 1)
        cfg = yaml.safe_load((MSRC / "step2/runs" / trace / f"{rest}_c1/raw/run_config.yaml").read_text())
        for a in arch_of(cfg): routed(a)
        jobs.append(preset_job("step2", p.stem, S2 / "runtime", cfg))
    return jobs


def run(job, out):
    d = out / job["lane"]; d.mkdir(parents=True, exist_ok=True)
    work = d / f"{job['name']}.work.json"; log = d / f"{job['name']}.log"
    rt = job["runtime"].resolve()
    env = dict(os.environ, VIBESIM_PROFILE_DB=profile_db(job["runtime"]), VIBESIM_COLLECT_EXPORT=str(work))
    work.unlink(missing_ok=True)
    py = rt / ".venv/bin/python"
    binary = str(job["binary"] or rt / "target/release/simulator")
    cfg = copy.deepcopy(job["cfg"])
    if job["mode"] == "predict":
        cfg["log_dir"] = str(d / f"{job['name']}.run")
        cfgp = d / f"{job['name']}.config.json"; cfgp.write_text(json.dumps(cfg, indent=1))
        argv = [str(py), "-c", RUN_BIN, str(rt), binary, "timing-predict", str(cfgp)]
    else:
        cfg.setdefault("io", {})["log_dir"] = str(d / f"{job['name']}.run")
        cfg.pop("sweep", None)
        cfgp = d / f"{job['name']}.yaml"; cfgp.write_text(yaml.safe_dump(cfg, sort_keys=False))
        argv = [str(py), "-c", RUN_BIN, str(rt), binary, "build-cache-only", str(cfgp)]
    with log.open("w") as f:
        rc = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    units = json.loads(work.read_text())["units"] if work.exists() else None
    return job, rc, units


def main():
    out = Path(sys.argv[1]).resolve(); want = set(sys.argv[2:])
    jobs = [j for j in lanes() if not want or j["lane"] in want]
    rows = []
    with ThreadPoolExecutor(12) as ex:
        for job, rc, units in ex.map(lambda j: run(j, out), jobs):
            kinds = Counter()
            for u in units or []:
                kinds[(u["kernel_kind"], u["backend"])] += len(u["specs"])
            rows.append(dict(lane=job["lane"], config=job["name"], runtime=job["runtime"].name, db=Path(profile_db(job["runtime"])).name,
                             exported=units is not None, missing=sum(kinds.values()),
                             by_kind=" ".join(f"{k}:{b}={n}" for (k, b), n in sorted(kinds.items()))))
            print(rows[-1], flush=True)
    with (out / "missing_by_config.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
