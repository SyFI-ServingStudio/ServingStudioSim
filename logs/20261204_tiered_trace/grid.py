"""Two-pass, restartable KV-capacity sweep. Launches from the worktree root."""
import argparse
from itertools import product
from pathlib import Path
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import yaml

from metrics import STUDY, LO, HI, queue_metrics

LAYOUTS=('tp8','owner_g8','owner_g4')
DRAM=(0,150,300,600)
SSD=(0,4,16,64)
TRACES={'agentx':64,'v31':50}
COARSE=set(product((0,150,600),(0,16)))
LOG=STUDY/'grid'
LOG.mkdir(exist_ok=True)
PRESETS=LOG/'presets'
PRESETS.mkdir(exist_ok=True)


def run_path(t,l,c,d,s):
    if (d,s)==(150,64):
        mode='tier'
    elif (d,s)==(0,0) and c==TRACES[t]:
        mode='control'
    else:
        mode=f'd{d}_s{s}'
    return STUDY/'runs'/t/f'{l}_{mode}_c{c}'


def details(run):
    summary=json.loads((run/'summary.json').read_text())
    assert summary['cause']=='DurationReached' and summary['sim_ms']==HI
    gate=queue_metrics(run/'raw')
    t=pq.read_table(run/'raw/request_state.parquet',columns=['logging_time','decode_tokens_cum'])
    bounds=np.interp([LO,HI],t['logging_time'].to_numpy(),t['decode_tokens_cum'].to_numpy())
    return (bounds[1]-bounds[0])/((HI-LO)/1000)/8,float(gate['ttft_gate_s']),gate['stop_reason']


def preset(t,l,c,d,s):
    run=run_path(t,l,c,d,s)
    base=yaml.safe_load((STUDY/'presets'/f'{t}_{l}_control_c{TRACES[t]}.yaml').read_text())
    base['workload']['max_concurrency']=c
    base['io']['log_dir']=str(run)
    w=base['pools']['main']['groups'][0]['worker']
    if d:
        w.update(dram_tier_gb=d,dram_tier_gb_per_s=50.,dram_tier_writes='hbm-evictions-exclusive')
    if s:
        w.update(ssd_tier_gb=s*1000/8,ssd_tier_gb_per_s=10.,
                 ssd_tier_writes='dram-evictions' if d else 'every-context')
    if d or s:
        w.update(prefix_tier_max_read_wait_ms=1000.,prefix_tier_read_wait_policy='pass-over')
    p=PRESETS/f'{t}_{run.name}.yaml'
    p.write_text(yaml.safe_dump(base,sort_keys=False))
    return p


def lower_stop(t,l,c,d,s):
    for i in range(4):
        low=TRACES[t]*2**i
        if low>=c:
            break
        run=run_path(t,l,low,d,s)
        if (run/'.complete').exists():
            why=queue_metrics(run/'raw')['stop_reason']
            if why:
                return f'c{low}: {why}'
    return ''


def run_wave(label,cells):
    paths=[]
    for t,l,c,d,s in cells:
        run=run_path(t,l,c,d,s)
        if not (run/'.complete').exists():
            paths.append(preset(t,l,c,d,s))
    if not paths:
        return
    subprocess.run(['free','-g'],check=True)
    slots=8
    print(label, len(paths), 'runs, parallelism',slots,flush=True)
    cmd=['uv','run','python','-m','launcher',*map(str,paths),'--no-gpu']
    for suffix,opts in [('plan',['--dry-run']),('log',['--no-plot','--parallelism',str(slots)])]:
        with (LOG/f'{label}.{suffix}').open('w') as f:
            subprocess.run(cmd+opts,stdout=f,stderr=subprocess.STDOUT,check=True)
    for t,l,c,d,s in cells:
        assert (run_path(t,l,c,d,s)/'.complete').exists()


def main():
    for i in range(4):
        cells=[(t,l,low*2**i,d,s) for t,low in TRACES.items() for l in LAYOUTS for d,s in sorted(COARSE)]
        run_wave(f'coarse{i}',cells)
    # Fill the entire 4x4 around every layout with a passing coarse point.
    # This includes all feasible coarse frontier layouts and avoids assuming monotonic throughput
    # or discarding a slower layout that might recover at a different capacity.
    for i in range(4):
        cells=[]
        for t,low in TRACES.items():
            c=low*2**i
            for l in LAYOUTS:
                completed=[run_path(t,l,c,d,s) for d,s in COARSE if (run_path(t,l,c,d,s)/'.complete').exists()]
                if not any(not details(r)[2] for r in completed):
                    # Still evaluate the maximum storage, the upper-capacity
                    # check before pruning an overloaded layout at this load.
                    pairs=[(600,64)]
                else:
                    pairs=list(product(DRAM,SSD))
                cells.extend((t,l,c,d,s) for d,s in pairs if (d,s) not in COARSE and not lower_stop(t,l,c,d,s))
        run_wave(f'fine{i}',cells)


if __name__=='__main__':
    main()
