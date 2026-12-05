"""Run frozen standalone simulator at up to 20 CPU processes, checking free memory before each submission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, fcntl, json, os, shutil, subprocess, sys, time, yaml
from concurrent.futures import wait, FIRST_COMPLETED
D=Path(__file__).resolve().parent
R=D/"runtime"
sys.path.insert(0,str(R))
from launcher.exec import _build_subprocess_env
from memory import target_budget
P=D.parents[2]
sys.path.insert(0,str(P/"tools/m4-pricing"))
from m4_pricing import routed,pricing_env,profile_db_key
base=D/"templates"
# Rerun knobs: pool width (the frozen study used 20) and a disk floor checked
# before each start (/raid holds the worktree; run dirs live on /scratch).
POOL=int(os.environ.get("M4_POOL","20"))
def disk_ok():
    gib=lambda p:shutil.disk_usage(p).free/2**30
    return gib(D)>50 and gib(D/"runs_verified")>200
def runtime_for(layout,budget=0):
    if (D/"calibrated_wide.enabled").exists() and (layout.startswith("owner_") or (layout in ("dp8","tp8") and budget>8192)):
        return D/"runtime_wide"
    return D/("runtime_pp" if layout in ("pp8","virtual") else "runtime_cp" if layout.startswith("cp") else "runtime")
def make(trace,layout,c,version,src,duration):
    archbase=layout if layout in ("tp8","owner_g8","owner_g4") else "owner_g8"
    cfg=yaml.safe_load((base/f"agentx_{archbase}_d600_s16_c128.yaml").read_text())
    g=cfg["pools"]["main"]["groups"][0]
    arch=g["arch"]
    if layout=="dp8":
        arch.update(type="minimax_m4_dp_attn_ep_moe_dspark",dp_size=8)
        for k in ["tp_size","draft_nccl_all_reduce"]: arch.pop(k,None)
    if layout.startswith("cp"):
        arch.update(type="minimax_m4_cp_prefill_ep_moe",tp_size=int(layout[2:]))
        for k in ["dp_size","draft_nccl_all_reduce","draft_tokens"]: arch.pop(k,None)
    else: arch["draft_tokens"]=0
    w=g["worker"]
    for field in ("draft_tokens","acceptance_seed"): w.pop(field,None)
    w.update(type="chunked_prefill",external_decode=True,pending_order="shortest-prefill-first",srpt=True,
        force_schedule_after_ms=10000.,load_budget_low_tokens=2048,load_budget_backlog_lo_tokens=16384,
        load_budget_backlog_hi_tokens=131072,attn_gpu_memory_gb={"dp8":9,"owner_g4":39,"cp4":39,"cp2":29,"cp1":9}.get(layout,44))
    if version not in ("main","smoke","smoke2"):
        width=(int(layout[2:]) if layout.startswith("cp") else {"tp8":8,"owner_g4":4,"owner_g8":8,"dp8":1,"pp8":1}[layout])
        w["attn_gpu_memory_gb"]=target_budget(width)
        if version=="fifo":
            w.update(pending_order="fifo",srpt=False,force_schedule_after_ms=0.0,load_budget_low_tokens=0,load_budget_backlog_lo_tokens=0,load_budget_backlog_hi_tokens=0)
        elif version=="short":
            w.update(force_schedule_after_ms=2000.,load_budget_low_tokens=4096)
        if version in ("owner1k","owner2k"):
            w.update(max_batch_tokens=1024 if version=="owner1k" else 2048,load_budget_low_tokens=512,
                     load_budget_backlog_lo_tokens=4096,load_budget_backlog_hi_tokens=16384)
        if version=="risk_first":w.update(force_schedule_hits_first=True,force_schedule_hits_first_when_at_risk=True)
        if version=="queue_io":w.update(prefix_tier_max_read_wait_ms=0.)
        if version=="fifo_strict":w.update(pending_order="fifo",srpt=False,force_schedule_after_ms=0.,prefix_tier_max_read_wait_ms=0.)
        if version=="fair_long": w["force_schedule_after_ms"]=60000.
        if version=="budget4k": w["load_budget_low_tokens"]=4096
        if version=="fifo_budget": w.update(pending_order="fifo",srpt=False)
        if version in ("dram32","dram150"): w["dram_tier_gb"]=int(version[4:])
        if version=="dram_half":w["dram_tier_gb_per_s"]*=.5
        if version=="ssd_half":w["ssd_tier_gb_per_s"]*=.5
        if version=="tier_double":
            w["dram_tier_gb_per_s"]*=2
            w["ssd_tier_gb_per_s"]*=2
        if version=="hbm":
            for k in list(w):
                if k.startswith(("dram_tier_","ssd_tier_","prefix_tier_")): w.pop(k)
    if layout.startswith("cp") and "dram_tier_gb" in w:
        # The CP worker has one scheduler partition. Only the source owner
        # retains the complete KV after a request exits. Pool the 8 host banks'
        # capacity but charge one full copy and a single bank per read.
        w["dram_tier_gb"]*=8
        w["ssd_tier_gb"]*=8
        if version=="cp_parallel_tiers":
            w["dram_tier_gb_per_s"]*=8
            w["ssd_tier_gb_per_s"]*=8
    if layout=="pp8":
        orig=yaml.safe_load((base/"pp8.yaml").read_text())
        orig["io"]=cfg["io"]
        orig["pools"]["stage"]["placement"]="least-queued"
        pw=orig["pools"]["stage"]["groups"][0]["worker"]
        pw.update({k:v for k,v in w.items() if k.startswith(("dram_tier_","ssd_tier_","prefix_tier_","force_schedule","load_budget_"))})
        pw.update(pending_order=w["pending_order"],srpt=w["srpt"],prefix_tier_balanced_load=True)
        if version=="pp4k":
            pw["max_batch_tokens"]=4096
            orig["pools"]["stage"]["groups"][0]["arch"]["max_batch_tokens"]=4096
        cfg=orig
    if version.startswith(("fixed_","greedy_")):
        budget=int(version.split("_")[1])
        group=cfg["pools"]["stage" if layout=="pp8" else "main"]["groups"][0]
        group["worker"].update(max_batch_tokens=budget,load_budget_low_tokens=0,load_budget_backlog_lo_tokens=0,load_budget_backlog_hi_tokens=0)
        group["arch"]["max_batch_tokens"]=max(8192,budget) if layout!="pp8" else budget
        if version.startswith("greedy_"):
            assert layout=="pp8"
            group["worker"].update(microbatch_split="greedy",min_microbatch_tokens=0)
        override=D/"budget_preflight"/f"{layout}_{budget}"/"selected.json"
        if override.exists():
            plan=json.loads(override.read_text())
            if plan.get("arch_cap"):group["arch"]["max_batch_tokens"]=plan["arch_cap"]
    cfg.pop("analyze_subjects",None)
    cfg["workload"]=dict(trace_files=[str(src)],input_file_format="text-generation-session-execution-v2",
        input_file_tags=["dependency"] if trace=="agentx" else [],arrival_mode="saturated",max_concurrency=c,
        request_rate=1.0,tick_dt_us=100,run_to_end=False,duration_ms=duration,tree_idle_cap_s=300.,system_idle_cap_s=10.)
    run=D/"runs_verified"/version/f"{trace}_{layout}_c{c}"
    run.mkdir(parents=True,exist_ok=True)
    cfg["io"].update(log_dir=str(run),cost_log_mode="full",kv_log_stride=256,log_stage_transitions=False,log_output_token_times=True,log_level="warn")
    for pool in cfg["pools"].values():
        for group in pool["groups"]:routed(group["arch"])
    preset=D/"presets_verified"/f"{version}_{run.name}.yaml"
    preset.parent.mkdir(parents=True,exist_ok=True)
    preset.write_text(yaml.safe_dump(cfg,sort_keys=False))
    return run,preset
def spawn_when_available(command, log, env, runtime):
    # All campaigns share a start lock. Count the kernel-visible processes, including
    # the preliminary budget control launched before the lock was introduced.
    while True:
        with (D/"cpu.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            active=0
            for proc in Path("/proc").glob("[0-9]*/cmdline"):
                try: args=proc.read_bytes().split(b"\0")
                except OSError: continue
                if len(args)>2 and args[1] in (b"run",b"timing-predict") and str(D).encode() in args[2]: active+=1
            free=int(subprocess.check_output(["free","-g"],text=True).splitlines()[1].split()[6])
            if active<POOL and free>210 and disk_ok():
                return subprocess.Popen(command,cwd=runtime,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        time.sleep(2)
def run_one(args):
    folder,_=args
    with (folder/"coordinate.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return run_locked(args)
def run_locked(args):
    folder,preset=args
    if (folder/"success").exists(): return
    layout=folder.name.split("_",1)[1].rsplit("_c",1)[0];budget=int(folder.parent.name.split("_")[1]) if folder.parent.name.startswith("fixed_") else 0
    runtime=runtime_for(layout,budget)
    env=_build_subprocess_env()
    env["PYTHONPATH"]=str(runtime)+os.pathsep+env["PYTHONPATH"]
    env.update(SERVINGSTUDIO_NO_GPU="1",OPENBLAS_NUM_THREADS="1",RAYON_NUM_THREADS="1",OMP_NUM_THREADS="1",TOKIO_WORKER_THREADS="1")
    pricing_env(env,runtime)
    if not folder.parent.name.startswith(("fixed_","greedy_")):env["M4_CHUNK_OBSERVATIONS"]=str(folder/"chunks.csv")
    with (folder/"stdout.log").open("w") as f:
        ret=spawn_when_available([runtime/"target/release/simulator","run",preset,"--error-json",folder/"error.json"],f,env,runtime)
        ret.wait()
    if ret.returncode==0:
        (folder/"failure").unlink(missing_ok=True)
        (folder/"error.json").unlink(missing_ok=True)
    (folder/("success" if ret.returncode==0 else "failure")).write_text(str(ret.returncode))
    print(folder.name,ret.returncode,flush=True)
from functools import lru_cache
@lru_cache(maxsize=None)
def historical(campaign,trace,layout):
    points=[]
    for root,version in ((D/'runs_verified',campaign),(D/'runs_verified','production'),(D/'runs',campaign)):
        for summary in (root/version).glob(f'{trace}_{layout}_c*/summary.json'):
            try:
                info=json.loads(summary.read_text())
                points.append((int(summary.parent.name.rsplit('_c',1)[1]),info['wall_s']))
            except (KeyError,ValueError):continue
        if points:break
    return points
def priority(task):
    run=task[0]
    trace,rest=run.name.split('_',1)
    layout,num=rest.rsplit('_c',1);load=int(num)
    points=historical(run.parent.name,trace,layout)
    if points:
        return min(points,key=lambda p:abs(p[0]-load)/max(p[0],load))[1]
    return load*(4 if layout=='tp8' else 1)
def rolling(tasks):
    remaining=sorted({str(p): (r,p) for r,p in tasks if not (r/"success").exists()}.values(),key=priority,reverse=True)
    print(subprocess.check_output(["free","-g"],text=True),flush=True)
    print(f"{len(remaining)} unfinished coordinates, longest first; rolling pool {POOL}",flush=True)
    with ThreadPoolExecutor(max_workers=POOL) as ex:
        active=set()
        for task in remaining:
            if len(active)==POOL:
                done,active=wait(active,return_when=FIRST_COMPLETED)
                for f in done:f.result()
            while int(subprocess.check_output(["free","-g"],text=True).splitlines()[1].split()[6])<=210:time.sleep(2)
            active.add(ex.submit(run_one,task))
        for f in active:f.result()
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("version");ap.add_argument("traces");ap.add_argument("layouts");ap.add_argument("loads")
    ap.add_argument("--ms",type=int,default=10800000)
    ap.add_argument("--file",type=Path); a=ap.parse_args()
    tasks=[make(t,l,int(c),a.version,a.file or D.parent/"step0"/("agentx_long.csv" if t=="agentx" and a.version!="main" else f"{t}.csv"),a.ms) for t in a.traces.split(",") for c in a.loads.split(",") for l in a.layouts.split(",")]
    rolling(tasks)
