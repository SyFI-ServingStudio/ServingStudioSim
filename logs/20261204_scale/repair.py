"""Repair depleted input or undersized draft pools, preserving the other budget."""
import json,re,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import yaml
from prepare import D,make,trace_file,budget
from runpool import run_one

def candidates(family):
    prefix='corrected_' if family=='corrected' else ''
    for round_id in range(1,4):
        oldfamily=family if round_id==1 else f'{prefix}repair{round_id-1}'
        for summ in sorted((D/oldfamily).glob('*/*/summary.json')):
            old=summ.parent
            if not (old/'raw/run_config.yaml').exists():continue
            trace=old.parent.name
            layout,ep,k,c=re.fullmatch(r'(.+)_ep(\d+)_full_k(\d+)_c(\d+)',old.name).groups()
            ep,k,c=map(int,(ep,k,c))
            info=json.loads(summ.read_text())
            source=info['cause']!='DurationReached' or info['requests_total']-info['requests_finished']!=c
            r=json.loads((old/'metrics.json').read_text()) if (old/'metrics.json').exists() else {}
            draft=r.get('draft_fits') is False
            if not (source or draft):continue
            newfamily=f'{prefix}repair{round_id}'
            if (D/newfamily/trace/old.name/'summary.json').exists():continue
            cfg=yaml.safe_load((old/'raw/run_config.yaml').read_text())
            path=Path(cfg['workload']['trace_files'][0])
            reps=int(path.stem.split('_x')[-1]) if '_x' in path.stem else 1
            if source:
                per_pass=395308 if trace=='agentx' else 994110
                if info['requests_total']%per_pass==0:reps=max(1,info['requests_total']//per_pass)
                reps=max(reps+1,int(1.15*reps*10800000/max(1,info['sim_ms']))+1)
            slots=r.get('peak_projection_group_requests') if draft else r.get('draft_slots_per_group')
            if draft and budget(layout,ep,slots)[0]<=0:
                # The observed peak cannot fit together with model weights.
                (old/'infeasible.txt').write_text('peak draft pool exceeds available HBM\n')
                continue
            new,newp=make(trace,layout,ep,k,c,newfamily,slots=slots)
            upd=yaml.safe_load(newp.read_text())
            if not draft:
                upd['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb']=cfg['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb']
            upd['workload']['trace_files']=[str(trace_file(trace,k,reps))]
            newp.write_text(yaml.safe_dump(upd,sort_keys=False))
            yield new,newp
if __name__=='__main__':
    import time
    with ThreadPoolExecutor(4) as ex:
        live={}
        while True:
            for run,future in list(live.items()):
                if future.done():future.result();del live[run]
            for family in ('corrected','runs'):
                for task in candidates(family):
                    if task[0] not in live:live[task[0]]=ex.submit(run_one,task)
            if '--once' in sys.argv or (D/'repair.stop').exists():break
            time.sleep(25)
