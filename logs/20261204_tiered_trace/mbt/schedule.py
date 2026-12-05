"""Matched per-rank budget comparison, then SRPT at each layout's chosen budget."""
from itertools import product
from pathlib import Path
import csv
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import subprocess
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import yaml

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
sys.path.append(str(Path.cwd()))
from grid import run_path, STUDY, DRAM, SSD
from metrics import queue_metrics, token_intervals, LO, HI, writecsv
from publish_tables import read_rows, passing, order

LOADS={'agentx':(64,128,256),'v31':(100,200,400)}
LAYOUT=('owner_g8','owner_g4','tp8','dp8')
def budgets(l):
    return (4096,8192,16384) if l=='tp8' else (1024,2048,4096,8192)

def path(t,l,c,d,s,b,srpt,native_tp=False):
    old=run_path(t,l,c,d,s)
    if (l!='tp8' or native_tp) and b==8192 and not srpt and (old/'.complete').exists():
        return old
    family='tp8_nccl' if l=='tp8' and not native_tp else 'runs'
    return BASE/family/f'b{b}_srpt{srpt}'/t/f'{l}_d{d}_s{s}_c{c}'

def wave(name,points,native_tp=False):
    out=BASE/'presets';out.mkdir(exist_ok=True)
    presets=[]
    for t,l,c,d,s,b,srpt in points:
        run=path(t,l,c,d,s,b,srpt,native_tp)
        if (run/'.complete').exists():
            continue
        cfg=yaml.safe_load((STUDY/'presets'/f'{t}_{l}_control_c{64 if t=="agentx" else 50}.yaml').read_text())
        cfg['io']['log_dir']=str(run); cfg['workload']['max_concurrency']=c
        g=cfg['pools']['main']['groups'][0]; w=g['worker']
        if l=='tp8' and not native_tp: cfg['backends_file']=str(BASE/'tp8_backends.yaml')
        g['arch']['max_batch_tokens']=max(8192,b)
        w['max_batch_tokens']=b
        if srpt:
            w['srpt']=True
        if d: w.update(dram_tier_gb=d,dram_tier_gb_per_s=50.,dram_tier_writes='hbm-evictions-exclusive')
        if s: w.update(ssd_tier_gb=s*1000/8,ssd_tier_gb_per_s=10.,ssd_tier_writes='dram-evictions' if d else 'every-context')
        if d or s: w.update(prefix_tier_max_read_wait_ms=1000.,prefix_tier_read_wait_policy='pass-over')
        suffix='_native' if native_tp else ''
        p=out/f'{t}_{l}_c{c}_d{d}_s{s}_b{b}_srpt{srpt}{suffix}.yaml'
        p.write_text(yaml.safe_dump(cfg,sort_keys=False));presets.append(str(p))
    if not presets: return
    # Interleave traces so parsing the multi-GB AgentX CSV is spread over the wave.
    from itertools import zip_longest
    traces=[[p for p in presets if Path(p).name.startswith(t+'_')] for t in LOADS]
    presets=[p for pair in zip_longest(*traces) for p in pair if p]
    memory=subprocess.check_output(['free','-g'],text=True)
    print(memory,name,len(presets),'independent CPU simulations, maximum 20',flush=True)
    cmd=['uv','run','python','-m','launcher']
    with (BASE/f'{name}.plan').open('w') as f:
        subprocess.run(cmd+presets+['--no-gpu','--dry-run'],stdout=f,stderr=subprocess.STDOUT,check=True)
    env=os.environ.copy()
    # Freeze the already-built release and avoid concurrent cargo/schema writers.
    from launcher.binaries import dep_info_inputs,record_build
    build=Path('target/release')
    binaries=BASE/'bin'; binaries.mkdir(exist_ok=True)
    for filename in ['simulator','analyze','deployment_schema.json']:
        shutil.copy2(build/filename,binaries/filename)
    root=Path.cwd()
    inputs=dep_info_inputs(root,[build/'simulator.d',build/'analyze.d'])
    record_build(binaries,root,inputs)
    env['VIBESIM_BIN_DIR']=str(binaries)
    def launch(p):
        with (BASE/'presets'/(Path(p).stem+'.log')).open('w') as f:
            subprocess.run(cmd+[p,'--no-gpu','--no-plot'],stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
    i=0
    active={}
    with ThreadPoolExecutor(max_workers=20) as pool, (BASE/f'{name}.memory.csv').open('w') as log:
        log.write('unix_s,free_GiB,active,submitted,total\n')
        while i<len(presets) or active:
            free=int(subprocess.check_output(['free','-g'],text=True).splitlines()[1].split()[3])
            reserved=sum(active.values())
            while i<len(presets) and len(active)<20:
                cost=20 if Path(presets[i]).name.startswith('agentx_') else 3
                if free-reserved-cost<=210: break
                f=pool.submit(launch,presets[i]); active[f]=cost; reserved+=cost; i+=1
            log.write(f'{time.time():.1f},{free},{len(active)},{i},{len(presets)}\n');log.flush()
            if active:
                done,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
                for f in done:
                    del active[f]
                    f.result()
            else:
                time.sleep(5)
    assert all((path(*p,native_tp=native_tp)/'.complete').exists() for p in points)

def quick(k):
    t,l,c,d,s,b,srpt=k
    run=path(*k);raw=run/'raw'
    gate=queue_metrics(raw)
    req=pq.read_table(raw/'request_slo.parquet',columns=['ttft_ms','arrival_time_ms','declared_prefix_tokens','fresh_prompt_tokens','target_output_tokens'])
    at,tt=req['arrival_time_ms'].to_numpy(),req['ttft_ms'].to_numpy()
    p90=np.percentile(tt[((at+tt)>=LO)&((at+tt)<HI)],90)
    cap=json.loads((raw/'kv_cache.json').read_text())['pools'][0]['result']['capacity_tokens']
    over=int(np.count_nonzero(sum(req[k].to_numpy() for k in ('declared_prefix_tokens','fresh_prompt_tokens','target_output_tokens'))>cap))
    return dict(trace=t,layout=l,concurrency=c,dram_GB_gpu=d,ssd_TB_node=s,mbt=b,srpt=srpt,
                output_tps=token_intervals(raw)['output_exact_tps'],ttft_p90_ms=p90,
                stop_reason=gate['stop_reason'],requests_over_pool_capacity=over,run_dir=str(run.relative_to(STUDY)))

def rank_points(points):
    with ProcessPoolExecutor(max_workers=6) as pool:
        return list(pool.map(quick,points))

def choose(pool):
    ok=[r for r in pool if passing(r)]
    return min(ok or pool,key=lambda r:(*order(r),r.get('mbt',8192)))

def keys(r):
    return tuple(r[k] for k in ('trace','layout','concurrency','dram_GB_gpu','ssd_TB_node'))

def main():
    base=read_rows();chosen=[]
    for t,loads in LOADS.items():
        for c,l in product(loads,LAYOUT[:3]):
            chosen.append(choose([r for r in base if (r['trace'],r['layout'],r['concurrency'])==(t,l,c)]))
    basepoints=[(*keys(r),b,0) for r in chosen for b in budgets(r['layout'])]
    dp=[(t,'dp8',c,d,s,8192,0) for t,loads in LOADS.items() for c,d,s in product(loads,DRAM,SSD)]
    wave('budget_and_dp8_tiers',basepoints+dp)
    check=rank_points(dp)
    writecsv(BASE/'dp8_tiers.csv',check)
    for t,loads in LOADS.items():
        for c in loads:
            chosen.append(choose([r for r in check if (r['trace'],r['concurrency'])==(t,c)]))
    reduced=[{k:r[k] for k in ('trace','layout','concurrency','dram_GB_gpu','ssd_TB_node','output_tps','ttft_p90_ms','stop_reason','requests_over_pool_capacity')} for r in chosen]
    writecsv(BASE/'tier_choices.csv',reduced)
    remaining=[(*keys(r),b,0) for r in chosen if r['layout']=='dp8' for b in budgets('dp8')]
    primary_off=rank_points(basepoints)
    main_on=[]
    for t,loads in LOADS.items():
        for c,l in product(loads,LAYOUT[:3]):
            r=choose([r for r in primary_off if (r['trace'],r['concurrency'],r['layout'])==(t,c,l)])
            main_on.append((*keys(r),r['mbt'],1))
    wave('dp8_budget_and_srpt',remaining+main_on)
    off=primary_off+rank_points(remaining)
    add=[]
    for t,loads in LOADS.items():
        for c,l in product(loads,LAYOUT):
            r=choose([r for r in off if (r['trace'],r['concurrency'],r['layout'])==(t,c,l)])
            add.append((*keys(r),r['mbt'],1))
    wave('srpt',add)
    writecsv(BASE/'cases.csv',off+rank_points(add))
    wave('native_tp_controls',[(*keys(r),4096,0) for r in chosen if r['layout']=='tp8'],native_tp=True)

if __name__=='__main__':main()
