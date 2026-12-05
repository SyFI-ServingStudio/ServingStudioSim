"""Export the MegaMoE (and any other) specs borrowed routing needs, one representative preset per
distinct (frozen runtime, arch block) of the M4 step-1/step-2 studies. CPU only, no GPU."""
import yaml, glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
M = "/raid/kanzhu/ServingStudio/wt-m4-method/logs/20261204_method"
W = "/raid/kanzhu/ServingStudio/wt-m4-routing"
E = W + "/logs/20261205_0_m4_borrowed_routing"
POP = W + "/tools/m4-routing/minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json"
D = M + "/step1"
def runtime_for(layout, budget):
    if os.path.exists(D + "/calibrated_wide.enabled") and (layout.startswith("owner_") or (layout in ("dp8", "tp8") and budget > 8192)):
        return "runtime_wide"
    return "runtime_pp" if layout in ("pp8", "virtual") else "runtime_cp" if layout.startswith("cp") else "runtime"
seen = {}
for f in sorted(glob.glob(D + "/presets_verified/*.yaml")):
    n = os.path.basename(f)[:-5]
    parts = n.split("_")
    budget = int(parts[1]) if parts[0] == "fixed" else 0
    layout = "_".join(parts[-3:-1]) if parts[-2].startswith("g") else parts[-2]
    c = yaml.safe_load(open(f))
    a = list(c["pools"].values())[0]["groups"][0]["arch"]
    rt = D + "/" + runtime_for(layout, budget)
    seen.setdefault((rt, layout, json.dumps(a, sort_keys=True)), f)
for f in sorted(glob.glob(M + "/step2/presets/*.yaml")):
    c = yaml.safe_load(open(f)); a = c["pools"]["main"]["groups"][0]["arch"]
    seen.setdefault((M + "/step2/runtime", "s2", json.dumps(a, sort_keys=True)), f)
os.makedirs(E + "/work/all", exist_ok=True); os.makedirs(E + "/presets/export", exist_ok=True)
jobs = []
for i, ((rt, layout, _), f) in enumerate(sorted(seen.items())):
    c = yaml.safe_load(open(f))
    if "sweep" in c:
        c["sweep"] = {k: [v[0]] if isinstance(v, list) else v for k, v in c["sweep"].items()}
    name = f"{i:02d}_{os.path.basename(rt)}_{os.path.basename(f)[:-5]}"
    c["io"]["log_dir"] = f"{E}/export_runs/{name}"
    a = list(c["pools"].values())[0]["groups"][0]["arch"]
    a["routing"] = "popularity"; a["expert_popularity_file"] = POP
    p = f"{E}/presets/export/{name}.yaml"
    yaml.safe_dump(c, open(p, "w"), sort_keys=False)
    env = dict(os.environ, SERVINGSTUDIO_NO_GPU="1", OMP_NUM_THREADS="4")
    if rt.endswith("runtime_wide"): env["VIBESIM_PROFILE_DB"] = D + "/wide_reference/analytic_db"
    if layout == "virtual": env["VIBESIM_PROFILE_DB"] = D + "/ideal_reference/analytic_db"
    jobs.append((rt, p, f"{E}/work/all/{name}.json", env))
def run(j):
    rt, p, out, env = j
    with open(out + ".log", "w") as log:
        r = subprocess.run(["uv", "run", "--frozen", "python", "-m", "launcher", p, "--export-missing", out],
                           cwd=rt, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(os.path.basename(out), r.returncode, flush=True)
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
    list(ex.map(run, jobs))
