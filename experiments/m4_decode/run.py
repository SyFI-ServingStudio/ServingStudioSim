"""MiniMax-M4 decode sweep, run from this checkout.

usage: OUT=<run root> POOL=16 uv run --no-sync python experiments/m4_decode/run.py \
           <trace> <layout>[,<layout>...] <k> <c>[,<c>...]

trace   agentx | v31: independent requests whose prefix is already resident in the target KV,
        one input token each (step-2 folding, trace/m4/decode/<trace>_full_k<k>.csv)
k       DSpark draft depth: 0 (plain decode) or 8 (speculative, per-trace acceptance column)
layout  ideal<N>  one virtual device runs the whole model (TP1 / EP1) with every kernel's time
                  divided by N and unbounded HBM; it stands for N GPUs (presets/ideal.yaml)

GPU=<gpu_name> reprices on that GPU's rows (default NVIDIA B200). DURATION_MS overrides the 3 h duration (smoke tests). BACKENDS_FILE (absolute path) sets the preset's
backends_file, e.g. a best-of-N mega_moe list. Simulator and profile DB: this checkout's.
"""
import os, re, subprocess, sys, time, yaml
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]
OUT = Path(os.environ["OUT"])
POOL = int(os.environ.get("POOL", "16"))
DB = TREE / "profiling/profile_db"
# Copies of each trace (tile.py): the ideal stands for 64 GPUs and drains one copy in < 1 h.
TILE = {"agentx": 16, "v31": 8}
sys.path.insert(0, str(TREE))
from launcher.exec import _build_subprocess_env  # noqa: E402


def preset(trace, layout, k, c, folder):
    m = re.fullmatch(r"ideal(\d+)", layout)
    if not m:
        raise SystemExit(f"unknown layout {layout}")
    cfg = yaml.safe_load((HERE / "presets/ideal.yaml").read_text())
    if os.environ.get("GPU"):  # e.g. GPU="NVIDIA B300": same deployment priced on another GPU's rows
        cfg = yaml.safe_load(yaml.safe_dump(cfg, sort_keys=False).replace("NVIDIA B200", os.environ["GPU"]))
    wl = cfg["workload"]
    wl["trace_files"] = [f"trace/m4/decode/{trace}_full_k{k}_x{TILE[trace]}.csv"]
    wl["input_file_tags"] = ["speculative"] if k else []
    wl["max_concurrency"] = c
    if os.environ.get("DURATION_MS"):
        wl["duration_ms"] = int(os.environ["DURATION_MS"])
    cfg["io"]["log_dir"] = str(folder)
    if os.environ.get("BACKENDS_FILE"):
        cfg["backends_file"] = os.environ["BACKENDS_FILE"]
    group = cfg["pools"]["main"]["groups"][0]
    arch, w = group["arch"], group["worker"]
    w["gpu_time_multiplier"] = 1 / int(m.group(1))
    arch["draft_tokens"] = k
    if k:
        w["draft_tokens"] = k
    else:
        w["type"] = "chunked_prefill"
        for key in ("draft_tokens", "acceptance_seed"):
            w.pop(key, None)
    path = folder / "preset.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def free_gib():
    return int(subprocess.check_output(["free", "-g"], text=True).splitlines()[1].split()[6])


def one(task):
    trace, layout, k, c = task
    folder = OUT / f"{trace}_{layout}_k{k}_c{c}"
    if (folder / "success").exists():
        return folder.name, "skip"
    folder.mkdir(parents=True, exist_ok=True)
    path = preset(trace, layout, k, c, folder)
    env = _build_subprocess_env()
    env["PYTHONPATH"] = str(TREE) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(SERVINGSTUDIO_NO_GPU="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1",
               OMP_NUM_THREADS="1", TOKIO_WORKER_THREADS="1", VIBESIM_PROFILE_DB=str(DB))
    head = subprocess.check_output(["git", "-C", str(TREE), "rev-parse", "HEAD"], text=True).strip()
    (folder / "runtime.txt").write_text(f"{TREE}\n{DB}\n{head}\n")
    while free_gib() <= 210:
        time.sleep(2)
    t = time.time()
    with (folder / "stdout.log").open("w") as f:
        rc = subprocess.run([TREE / "target/release/simulator", "run", path, "--error-json",
                             folder / "error.json"], cwd=TREE, stdout=f, stderr=subprocess.STDOUT,
                            env=env).returncode
    (folder / "failure").unlink(missing_ok=True)
    (folder / ("success" if rc == 0 else "failure")).write_text(str(rc))
    print(folder.name, rc, round(time.time() - t, 1), flush=True)
    return folder.name, rc


def main():
    trace, layouts, k = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
    loads = [int(c) for c in sys.argv[4].split(",")]
    tasks = [(trace, l, k, c) for l in layouts for c in loads]
    with ThreadPoolExecutor(POOL) as ex:
        res = list(ex.map(one, tasks))
    bad = [r for r in res if r[1] not in (0, "skip")]
    print("SWEEP_DONE", len(res), "failed", bad, flush=True)


if __name__ == "__main__":
    main()
