"""Step-2 inputs with one coordinated EP group per NVL72 allocation."""
import csv, fcntl, hashlib, json, math, os, tempfile
from pathlib import Path
import sys
import yaml

D=Path(__file__).resolve().parent
R=D.parents[1]
S=D.parent/'20261204_method/step2'  # this tree's Step 2 rerun (traces identical to the frozen ones)
sys.path.insert(0,str(R/'tools/m4-pricing'))
from m4_pricing import routed
TPL={'owner_g8':8,'owner_g4':4,'dp8':1,'tp8':8}
WINDOW_BYTES=32768*20480
BASE=[1,2,4,8,12,16,24,32,48,64,80,96,128,256]

def weights(tp,ep):
    with (D/'weights.csv').open() as f:
        row=next(r for r in csv.DictReader(f) if int(r['tp'])==tp and int(r['ep'])==ep)
    return int(row['target_weight_bytes']),int(row['draft_weight_bytes'])

def budget(layout,ep,slots=None):
    tp=TPL[layout]
    default=64 if layout=='tp8' else 48*tp
    if slots is None: slots=default
    target,draft=weights(tp,ep)
    return (259.2-16-(target+draft+slots*WINDOW_BYTES/tp)/1e9),slots

def trace_file(trace,k,repeats,cohort="full"):
    src=S/'traces'/f'{trace}_{cohort}_k{k}.csv'
    if repeats==1: return src
    out=D/'traces'/f'{src.stem}_x{repeats}.csv'
    out.parent.mkdir(exist_ok=True)
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if out.exists(): return out
        out.parent.mkdir(exist_ok=True)
        # Preserve original ids/order on the first pass; use disjoint ids afterwards.
        with out.with_suffix('.tmp').open('w') as dst:
            for i in range(repeats):
                with src.open() as f:
                    header=next(f)
                    if not i: dst.write(header)
                    for line in f:
                        if not i: dst.write(line)
                        else:
                            fields=line.rstrip('\n').split(',')
                            fields[0]=str(int(fields[0])+i*1000000)
                            fields[3]=str(int(fields[3])+i*1000000)
                            dst.write(','.join(fields)+'\n')
        out.with_suffix('.tmp').replace(out)
    return out

def make(trace,layout,ep,k,c,family='runs',duration=10800000,slots=None):
    tp=TPL[layout]
    cohort='fit' if family.startswith('corrected_fit') else 'full'
    cfg=yaml.safe_load((S/'runs'/trace/f'{layout}_{cohort}_k{k}_c1/raw/run_config.yaml').read_text())
    group=cfg['pools']['main']['groups'][0]
    arch=group['arch']
    routed(arch)['dp_size']=ep//tp
    if layout!='dp8': arch['tp_size']=tp
    gb,slots=budget(layout,ep,slots)
    group['worker']['attn_gpu_memory_gb']=gb
    # Supply additional complete passes only for coordinates capable of draining the source.
    reps=1
    if (family in ('runs','fixed_ep8') or family.startswith('corrected')) and ep>=16 and c>=128 and (k or ep>=32 and c>=256):
        reps={16:2,32:3,64:5}[ep]
    cfg['workload'].update(trace_files=[str(trace_file(trace,k,reps,cohort))],max_concurrency=c,duration_ms=duration)
    run=D/family/trace/f'{layout}_ep{ep}_{cohort}_k{k}_c{c}'
    cfg['io'].update(log_dir=str(run),log_level='warn')
    preset=D/('presets_'+family)/trace/(run.name+'.yaml')
    preset.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=preset.parent,delete=False) as tmp:
        yaml.safe_dump(cfg,tmp,sort_keys=False)
    os.replace(tmp.name,preset)
    return run,preset

def grid():
    tasks=[]
    for trace in ['agentx','v31']:
        for ep in [16,32,64]:
            for l in TPL:
                for k in [8,0]:
                    loads=sorted(set(BASE+[ep*n for n in [4,6,8,12,16,24,32,48,64]]))
                    for c in loads:
                        tasks.append(make(trace,l,ep,k,c))
    return tasks

if __name__=='__main__':
    for trace in ['agentx','v31']:
        for k in [0,8]:
            f=S/'traces'/f'{trace}_full_k{k}.csv'
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            assert digest==json.loads((S/f'{trace}_trace.json').read_text())['files'][f.stem]['sha256']
    tasks=grid()
    print(len(tasks),'coordinates',flush=True)
