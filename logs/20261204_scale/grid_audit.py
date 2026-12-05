"""Compare every logged MegaMoE input with its own manifest's timing-grid limit."""
import json,re,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from prepare import D,S
from summarize import write

def grid_check(arg):
    run,tr,family=arg;out=D/'grid_checks'/family/tr/(run.name+'.json')
    if out.exists():return
    raw=run/'raw'
    m=json.loads(next((raw/'cost_manifest').glob('*.json')).read_text())['sections']
    sec,=[s for s in m if s['section']=='iter']
    i,slot=next((i,s) for i,s in enumerate(sec['slots']) if s['kind']=='mega_moe')
    cap=slot['kernel_config']['max_tokens_per_rank']
    total=outside=above_max=window=wo=flag=mx=0
    for p in (raw/'cost_log').glob('*.parquet'):
        for b in pq.ParquetFile(p).iter_batches(columns=['wall_start_ms','slot_input','slot_coverage'],batch_size=64):
            starts,ins,flags=b.columns
            idx=pa.array(ins.offsets.to_numpy()[:-1]+i)
            shapes=pc.take(ins.values,idx).to_pylist()
            ts=np.array([json.loads(s)['num_tokens'] for s in shapes]);max_t=int(max(ts,default=0))
            times=starts.to_numpy();wm=(times>=3600000)&(times<10800000)
            total+=len(ts);mx=max(mx,max_t);outside+=int((ts>cap).sum());above_max+=int((ts>8192).sum())
            flag+=int((pc.take(flags.values,pa.array(flags.offsets.to_numpy()[:-1]+i)).to_numpy()&1).sum())
            window+=int(wm.sum());wo+=int((wm&(ts>cap)).sum())
    mat=re.fullmatch(r'(.+?)(?:_ep(\d+))?_(?:full|fit)_k(\d+)_c(\d+)',run.name)
    l,ep,k,c=mat.groups()
    log=(run/'stdout.log')
    peaks=re.findall(rb'expert_input_peak=(\d+)',log.read_bytes()) if log.exists() else []
    allmax=max(map(int,peaks),default=None)
    r=dict(cohort='fit' if '_fit_' in run.name else 'full',all_steps_logged_peak=allmax,all_steps_verified=(allmax<=cap) if allmax is not None else None,family=family,trace=tr,layout=l,ep=int(ep or 8),k=int(k),concurrency=int(c),
        task='prefill' if 'prefill' in family else 'decode',grid_cap=cap,max_logged_rows=mx,sampled_steps=total,
        over_grid_steps=outside,over_8192_steps=above_max,flagged_moe_steps=flag,window_steps=window,window_over_grid=wo,
        status='ESTIMATED' if int(ep or 8)>8 else 'EP8_SIM')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r)+'\n')

def available():
    for base in list(D.iterdir())+[S/'runs']:
        if base.parent==D and (not base.is_dir() or base.name.startswith(('presets','coverage','rank_','grid_checks'))):continue
        ver='step2' if base==S/'runs' else base.name
        for p in base.glob('*/*/summary.json'):
            if not re.fullmatch(r'(tp8|dp8|owner_g[48])(?:_ep(\d+))?_(?:full|fit)_k[08]_c\d+',p.parent.name):continue
            run=p.parent
            if not list((run/'raw/cost_manifest').glob('*.json')):continue
            if not (D/'grid_checks'/ver/run.parent.name/(run.name+'.json')).exists():yield run,run.parent.name,ver
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        while True:
            for _ in ex.map(grid_check,sorted(available(),key=lambda a:('prefill' not in a[2],a[2]!='corrected'))):pass
            rows=[json.loads(p.read_text()) for p in (D/'grid_checks').glob('*/*/*.json')]
            write('grid_audit.csv',rows)
            if '--once' in sys.argv or (D/'grid.stop').exists():break
            time.sleep(20)
