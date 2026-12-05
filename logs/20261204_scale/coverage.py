"""Record per-coordinate sampled off-grid evidence on all decoder iterations, including arrivals."""
import csv,json,re,sys,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from prepare import D,S
from rank_wait import tasks,LO,HI
from summarize import write

def one(task):
    run,_,tr,l,ep,k,c,family=task
    out=D/'coverage_runs'/family/tr/(run.name+'.json')
    if out.exists():return
    raw=run/'raw'
    section,=[s for s in json.loads(next((raw/'cost_manifest').glob('*.json')).read_text())['sections'] if s['section']=='iter']
    slots=section['slots']
    idx=next(i for i,s in enumerate(slots) if s['kind']=='mega_moe')
    kinds=sorted({s['kind'] for s in slots});code=np.array([kinds.index(s['kind']) for s in slots])
    extrap=Counter();missing=Counter();total=nex=nm=noff=0;tmin=1<<30;tmax=0
    for f in (raw/'cost_log').glob('*.parquet'):
        for b in pq.ParquetFile(f).iter_batches(columns=['wall_start_ms','groups','slot_coverage','slot_input'],batch_size=32):
            ts,g,flags,inputs=b.columns
            offs=g.offsets.to_numpy()-g.offsets[0].as_py()
            dec=np.diff(np.r_[0,np.cumsum(g.flatten().field('decode_request_count').to_numpy(),dtype=np.int64)][offs])
            ok=(ts.to_numpy()>=LO)&(ts.to_numpy()<HI)&(dec>0)
            if not ok.any():continue
            fs=flags.flatten().to_numpy().reshape(len(ts),len(slots))[ok]
            # The real group request is in this slot, including padding.
            inp=pc.take(inputs.values,pa.array(inputs.offsets.to_numpy()[:-1][ok]+idx)).to_pylist()
            ns=[json.loads(s)['num_tokens'] for s in inp]
            tmin=min(tmin,min(ns));tmax=max(tmax,max(ns));noff+=sum(t>8192 for t in ns)
            total+=len(ns);nex+=int((fs&1).any(1).sum());nm+=int((fs&4).any(1).sum())
            for bit,count in [(1,extrap),(4,missing)]:
                for ix in np.unique(code[np.bitwise_or.reduce(fs,axis=0)&bit!=0]):
                    count[kinds[ix]]+=int((fs[:,code==ix]&bit).any(1).sum())
    z=dict(trace=tr,layout=l,ep=ep,k=k,concurrency=c,curve=family,samples=total,offgrid_steps=nex,uncovered_steps=nm,
           moe_input_t_min=tmin if total else None,moe_input_t_max=tmax if total else None,moe_above_8192_steps=noff,
           coverage_label=('NO_COVERAGE' if nm else 'EXTRAPOLATED' if nex or noff else 'IN_GRID') if total else 'NO_SAMPLES',
           extrapolated_kind_steps=dict(extrap),uncovered_kind_steps=dict(missing))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(z)+'\n')
if __name__=='__main__':
    families=['step2','corrected','runs']+[p+str(i) for p in ('corrected_repair','repair') for i in (1,2,3)]
    with ProcessPoolExecutor(3) as pool:
        while True:
            for _ in pool.map(one,[t for t in tasks(families) if not (D/'coverage_runs'/t[-1]/t[2]/(t[0].name+'.json')).exists()]):pass
            if '--once' in sys.argv or (D/'coverage.stop').exists():break
            time.sleep(20)
