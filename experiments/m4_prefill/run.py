"""MiniMax-M4 prefill sweep: every layout of the study, run from this checkout.

usage: OUT=<run root> POOL=40 uv run --no-sync python experiments/m4_prefill/run.py \
           <trace> <layout>[,<layout>...] <c>[,<c>...]

trace   agentx (3 h, AgentX long) | v31w300 (4 h, TraceLab v3.1 with tool waits clipped at 300 s, x10)
layout  tp8 dp8 cp1 cp2 cp4 cp8 owner_g4 owner_g8 pp8   step-1 deployments (presets/<trace>_<layout>.yaml)
        ppPdpD[_late][_even][_fl<N>]                    PP x (DP attention + EP MoE) from the pp8 preset:
                                                        _late dp_placement late-binding, _even dp_even_rank_split,
                                                        _fl<N> min_microbatch_tokens (= even-split floor)
        virtual                                         ideal device: one 65,536-row stage at 1/8 GPU time,
                                                        unbounded HBM, priced by inputs/ideal_analytic_db

Simulator: this checkout's target/release/simulator (cwd = checkout). Profile DB: this checkout's
profiling/profile_db, except `virtual` (its analytic DB is a hypothetical device, not measurements).
Only max_concurrency and io.log_dir vary between the runs of one layout.
"""
import os, re, subprocess, sys, time, yaml
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]
OUT = Path(os.environ["OUT"])
POOL = int(os.environ.get("POOL", "40"))
DB = TREE / "profiling/profile_db"
IDEAL_DB = HERE / "inputs/ideal_analytic_db"
BASE = {"tp8", "dp8", "cp1", "cp2", "cp4", "cp8", "owner_g4", "owner_g8", "pp8"}
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(HERE))
from launcher.exec import _build_subprocess_env  # noqa: E402
from memory import kv_budget_gb  # noqa: E402


def preset(trace, layout, c, folder):
    template = layout if layout in BASE else "pp8"
    cfg = yaml.safe_load((HERE / "presets" / f"{trace}_{template}.yaml").read_text())
    cfg["workload"]["max_concurrency"] = c
    cfg["io"]["log_dir"] = str(folder)
    if layout in BASE:
        path = folder / "preset.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return path
    group = cfg["pools"]["stage"]["groups"][0]
    arch, w = group["arch"], group["worker"]
    if layout == "virtual":
        arch.update(pp_size=1, max_batch_tokens=65536)
        for k in list(w):
            if k.startswith(("ssd_", "dram_", "prefix_tier_")):
                del w[k]
        w.update(attn_gpu_memory_gb=20_000_000, gpu_time_multiplier=.125, microbatch_split="greedy",
                 min_microbatch_tokens=0, max_batch_tokens=65536, load_budget_low_tokens=0,
                 load_budget_backlog_lo_tokens=0, load_budget_backlog_hi_tokens=0)
    else:
        m = re.fullmatch(r"pp(\d+)dp(\d+)(_late)?(_even)?(?:_fl(\d+))?", layout)
        if not m:
            raise SystemExit(f"unknown layout {layout}")
        pp, dp = int(m.group(1)), int(m.group(2))
        arch["pp_size"] = pp
        if dp > 1:
            arch["dp_size"] = dp
            w["dp_placement"] = "vllm-least-loaded"
        # Late binding is a placement (one shared queue, per-step offers); _even adds the even
        # rank split, whose per-rank floor is min_microbatch_tokens (_fl).
        if m.group(3):
            w["dp_placement"] = "late-binding"
        if m.group(4):
            w["dp_even_rank_split"] = True
        if m.group(5):
            w["min_microbatch_tokens"] = int(m.group(5))
        w["attn_gpu_memory_gb"] = kv_budget_gb(pp, dp)
    path = folder / "preset.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def free_gib():
    return int(subprocess.check_output(["free", "-g"], text=True).splitlines()[1].split()[6])


def one(task):
    trace, layout, c = task
    folder = OUT / f"{trace}_{layout}_c{c}"
    if (folder / "success").exists():
        return folder.name, "skip"
    folder.mkdir(parents=True, exist_ok=True)
    path = preset(trace, layout, c, folder)
    db = IDEAL_DB if layout == "virtual" else DB
    env = _build_subprocess_env()
    env["PYTHONPATH"] = str(TREE) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(SERVINGSTUDIO_NO_GPU="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1",
               OMP_NUM_THREADS="1", TOKIO_WORKER_THREADS="1", VIBESIM_PROFILE_DB=str(db),
               M4_CHUNK_OBSERVATIONS=str(folder / "chunks.csv"))
    head = subprocess.check_output(["git", "-C", str(TREE), "rev-parse", "HEAD"], text=True).strip()
    (folder / "runtime.txt").write_text(f"{TREE}\n{db}\n{head}\n")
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
    trace, layouts, loads = sys.argv[1], sys.argv[2].split(","), [int(c) for c in sys.argv[3].split(",")]
    tasks = [(trace, l, c) for l in layouts for c in loads]
    with ThreadPoolExecutor(POOL) as ex:
        res = list(ex.map(one, tasks))
    bad = [r for r in res if r[1] not in (0, "skip")]
    print("SWEEP_DONE", len(res), "failed", bad, flush=True)


if __name__ == "__main__":
    main()
