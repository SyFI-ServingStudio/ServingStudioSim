"""Rerun the 40 labeled step-1 prefill points on a chosen pricing DB, into a private run root.

usage: M4_PRICING_DB=<db root with step1_runtime*/> OUT=<run root> runtime/.venv/bin/python rerun.py [filter...]

Presets are the step-1 lane's own presets_verified/<version>_<name>.yaml (same coordinates and
workload); only io.log_dir changes. Runtime per layout and the simulator environment follow
step1/wave.py (runtime_for, run_locked); the DB is VIBESIM_PROFILE_DB=$M4_PRICING_DB/<runtime>.
Nothing under the pricing lane's runs_verified/ or presets_verified/ is written.
"""
import csv, os, subprocess, sys, time, yaml
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STEP1 = Path("/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261204_method/step1")
sys.path.insert(0, str(STEP1))
import wave  # noqa: E402  (step-1 helpers; import has no side effects)
from m4_pricing import pricing_env  # noqa: E402

KEPT = Path("/scratch/kanzhu/m4_rerun_20261205/db5_archive/step1/runs_verified/optimality_kept_runs.csv")
OUT = Path(os.environ["OUT"])
POOL = int(os.environ.get("POOL", "12"))


def free_gib():
    return int(subprocess.check_output(["free", "-g"], text=True).splitlines()[1].split()[6])


def one(run):
    version, name = run.split("/")
    folder = OUT / version / name
    if (folder / "success").exists():
        return name, "skip"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((STEP1 / "presets_verified" / f"{version}_{name}.yaml").read_text())
    cfg["io"]["log_dir"] = str(folder)
    preset = folder / "preset.yaml"
    preset.write_text(yaml.safe_dump(cfg, sort_keys=False))
    layout = name.split("_", 1)[1].rsplit("_c", 1)[0]
    runtime = wave.runtime_for(layout, 0)
    env = wave._build_subprocess_env()
    env["PYTHONPATH"] = str(runtime) + os.pathsep + env["PYTHONPATH"]
    env.update(SERVINGSTUDIO_NO_GPU="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1",
               OMP_NUM_THREADS="1", TOKIO_WORKER_THREADS="1",
               M4_CHUNK_OBSERVATIONS=str(folder / "chunks.csv"))
    pricing_env(env, runtime)
    (folder / "runtime.txt").write_text(f"{runtime}\n{env['VIBESIM_PROFILE_DB']}\n")
    while free_gib() <= 210:
        time.sleep(2)
    t = time.time()
    with (folder / "stdout.log").open("w") as f:
        rc = subprocess.run([runtime / "target/release/simulator", "run", preset, "--error-json",
                             folder / "error.json"], cwd=runtime, stdout=f, stderr=subprocess.STDOUT,
                            env=env).returncode
    (folder / ("success" if rc == 0 else "failure")).write_text(str(rc))
    print(name, rc, round(time.time() - t, 1), flush=True)
    return name, rc


def main():
    runs = [r["run"] for r in csv.DictReader(KEPT.open())]
    if sys.argv[1:]:
        runs = [r for r in runs if any(k in r for k in sys.argv[1:])]
    with ThreadPoolExecutor(POOL) as ex:
        res = list(ex.map(one, runs))
    bad = [r for r in res if r[1] not in (0, "skip")]
    print("RERUN_DONE", len(res), "failed", bad, flush=True)


if __name__ == "__main__":
    main()
