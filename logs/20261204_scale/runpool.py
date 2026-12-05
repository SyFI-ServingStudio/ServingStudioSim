"""CPU-only rolling pool shared by smoke, final runs, and capacity retries."""
import csv, fcntl, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from admission import can_start,processes,snapshot
from prepare import D,R,make,grid,budget,TPL
sys.path.insert(0,str(R))
from launcher.exec import _build_subprocess_env

def run_one(task):
    run,_=task
    run.mkdir(parents=True,exist_ok=True)
    with (run/'.work.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        _run_one(task)

def _run_one(task):
    run,preset=task
    if (run/'success').exists(): return
    # A scheduler can restart while its detached simulator finishes. Adopt the
    # original child and its manifest, or retry in a clean own raw directory.
    if (run/'stdout.log').exists() and (run/'stdout.log').stat().st_size:
        while any(path==preset for _,path,_ in processes()[0]):time.sleep(3)
    summary=run/'summary.json'
    if summary.exists() and (run/'stdout.log').exists() and 'INFO run complete' in (run/'stdout.log').read_text(errors='replace')[-1300:]:
        result=json.loads(summary.read_text())
        finished=result['cause']=='DurationReached' or 'prefill' in run.parent.parent.name or run.parent.parent.name=='smoke'
        if not (run/'raw/run_config.yaml').exists():shutil.copyfile(preset,run/'raw/run_config.yaml')
        (run/('success' if finished else 'failure')).write_text('0' if finished else '3')
        return
    if (run/'stdout.log').exists() and (run/'stdout.log').stat().st_size>0:
        archive=run/('interrupted_'+str(time.time_ns()))
        archive.mkdir()
        for item in ['stdout.log','error.json','failure','summary.json']:
            if (run/item).exists():(run/item).rename(archive/item)
        rawpath=run/'raw'
        if rawpath.exists():
            real=rawpath.resolve()
            real.rename(real.with_name(archive.name) if rawpath.is_symlink() else archive/"raw")
            real.mkdir()
    run.mkdir(parents=True,exist_ok=True)
    if os.environ.get('M4_SCALE_RAW_ROOT') and not (run/'raw').exists():
        raw=Path(os.environ['M4_SCALE_RAW_ROOT'])/run.relative_to(D)/'raw'
        raw.mkdir(parents=True,exist_ok=True)
        (run/'raw').symlink_to(raw,target_is_directory=True)
    env=_build_subprocess_env()
    env.update(SERVINGSTUDIO_NO_GPU='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',TOKIO_WORKER_THREADS='1',M4_SCALE_AUDIT='1')
    if '_ep8_' not in run.name:
        env['M4_SCALE_CURVES']=str(D/('smoke_curves.csv' if any(a in run.parts for a in ('smoke','fixed_ep8')) else 'kernel_curves.csv'))
        if any(a.startswith('corrected') for a in run.parts):
            env['M4_SCALE_CURVES']=str(D/'busiest_curves.csv')
        env['PYTHONPATH']=str(D/'bridge')+os.pathsep+env['PYTHONPATH']
    if 'corrected_mem_release' in run.parts or ((D/'compact.valid').exists() and 'corrected_mem_keep' not in run.parts):
        env['SERVINGSTUDIO_RELEASE_TERMINAL_TIMES']='1'
    runtime=R
    if any(a.endswith('prefill') for a in run.parts):
        from prepare import S
        runtime=S.parent/'step1/runtime'
        env['PYTHONPATH']=str(D/'bridge')+os.pathsep+str(runtime)+os.pathsep+env['PYTHONPATH']
    binary=runtime/'target/release/simulator'
    if runtime!=R and os.environ.get('M4_SCALE_PREFILL_BIN'):
        binary=Path(os.environ['M4_SCALE_PREFILL_BIN'])
    with (run/'stdout.log').open('a') as log:
        while True:
            with (D/'cpu.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if can_start(preset):
                    child=subprocess.Popen([str(binary),'run',str(preset),'--error-json',str(run/'error.json')],cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
                    break
            time.sleep(3)
        peak_kib=0
        while child.poll() is None:
            try:
                peak=next(line for line in Path(f'/proc/{child.pid}/status').read_text().splitlines() if line.startswith('VmHWM:'))
                peak_kib=max(peak_kib,int(peak.split()[1]))
            except (FileNotFoundError,StopIteration):pass
            try:child.wait(timeout=1.)
            except subprocess.TimeoutExpired:pass
        code=child.returncode
        (run/'host_memory.json').write_text(json.dumps({'peak_rss_GiB':peak_kib/1024**2,'release_terminal_times':'SERVINGSTUDIO_RELEASE_TERMINAL_TIMES' in env})+'\n')
    if code==0:
        shutil.copyfile(preset,run/'raw/run_config.yaml')
        (run/'failure').unlink(missing_ok=True)
        (run/'error.json').unlink(missing_ok=True)
        info=json.loads((run/'summary.json').read_text())
        ep=int(re.search(r'_ep(\d+)_',run.name)[1])
        if info['num_gpus']!=ep or (not any(a.endswith('prefill') or a=='smoke' for a in run.parts) and (info['cause']!='DurationReached' or info['sim_ms']!=10800000)):
            code=3
    (run/('success' if code==0 else 'failure')).write_text(str(code))
    print(run.parent.name,run.name,code,flush=True)

def rolling(tasks):
    import yaml
    def priority(task):
        name=task[0].name
        ep,k,c=map(int,re.search(r'_ep(\d+)_(?:full|fit)_k(\d+)_c(\d+)',name).groups())
        return (min(c,ep*40)*ep*(1 if k else 2),ep,c)
    todo=sorted((t for t in tasks if not (t[0]/'success').exists()),key=priority,reverse=True)
    print('queued',len(todo),flush=True)
    with ThreadPoolExecutor(max_workers=20) as pool:
        list(pool.map(run_one,todo))
if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        tasks=[make('agentx',l,ep,k,64,'smoke',3000) for ep in (16,32,64) for l in TPL for k in (0,8)]
    elif sys.argv[1:]==['fixed_ep8']:
        tasks=[make('agentx','owner_g8',ep,8,c,'fixed_ep8') for ep in (16,32,64) for c in (ep*4,ep*8,ep*16)]
    elif sys.argv[1:]==['baseline']:
        tasks=[make(t,'owner_g8',8,k,c,'baseline') for t in ('agentx','v31') for k in (8,0) for c in (16,24,32,64)]
        # Reproduce Step 2's original weight/draft/target reservation exactly.
        import yaml
        for run,p in tasks:
            cfg=yaml.safe_load(p.read_text());cfg['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb']=44
            p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    else:
        tasks=grid()
    rolling(tasks)
