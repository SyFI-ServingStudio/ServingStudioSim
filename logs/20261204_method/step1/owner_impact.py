"""Audit sampled decode and scale steps for input rows beyond the pre-fix EP cap."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from reduce import D,write
def one(f):
    m=json.loads(f.read_text())['sections']
    path=f.parent.parent/'cost_log'/(f.stem+'.parquet')
    if not path.exists():return None
    specs={s['section']:(i,v['kernel_config']['max_tokens_per_rank']) for s in m for i,v in enumerate(s['slots']) if v['kind']=='mega_moe' and 'max_tokens_per_rank' in v['kernel_config']}
    if not specs:return None
    total=outside=peak=0;mincap=2**32
    for b in pq.ParquetFile(path).iter_batches(batch_size=128,columns=['section','slot_input']):
        for k,indices in __import__('itertools').groupby(range(len(b)),lambda j:b[0][j].as_py()):
            if k not in specs:continue
            idx,cap=specs[k];mincap=min(mincap,cap)
            for j in indices:
                text=b[1][j].values[idx].as_py()
                if not text:continue
                n=json.loads(text)['num_tokens'];total+=1;outside+=int(n>cap);peak=max(peak,n)
    return dict(run=str(f.parent.parent.parent),worker=f.stem,max_grid=mincap,max_observed_rows=peak,logged_steps=total,outside=outside)
def main():
    step2=D.parent/'step2'
    scale=D.parents[3]/'wt-m4-scale/logs/20261204_scale'
    files=[f for name in ('runs','reserve_runs') for f in (step2/name).glob('*/*owner*/raw/cost_manifest/*.json')]
    files.extend(f for f in scale.rglob('**/raw/cost_manifest/*.json') if 'owner' in str(f) and '/smoke/' not in str(f) and 'success' in {x.name for x in f.parents[2].iterdir()})
    with ThreadPoolExecutor(6) as pool:
        rows=[r for r in pool.map(one,files) if r];write('owner_external_impact.csv',rows)
    for t in ('step2','wt-m4-scale'):
        rr=[r for r in rows if t in r['run']]
        print(t,len(rr),sum(r['logged_steps'] for r in rr),sum(r['outside'] for r in rr),max((r['max_observed_rows'] for r in rr),default=0))
if __name__=='__main__':main()
