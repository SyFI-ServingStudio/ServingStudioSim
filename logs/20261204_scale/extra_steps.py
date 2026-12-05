"""For loads with zero pure decode samples, retain mixed one-token admissions as a second view."""
import csv,json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from reduce import D,LO,HI,fold,GROUPS
from summarize import write

def one(arg):
    p,r=arg
    run=p.parent;out=run/'mixed_batch.csv';raw=run/'raw'
    if out.exists():return
    manifest=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections']
    plan=fold.cost_plan(next(s for s in manifest if s['section']=='iter'))
    totals=defaultdict(lambda:np.zeros(2+len(GROUPS)))
    for file in (raw/'cost_log').glob('*.parquet'):
        for b in pq.ParquetFile(file).iter_batches(columns=['wall_start_ms','groups','total_time_ms','slot_time_ms'],batch_size=192):
            t,g,dt,slot=b.columns
            off=g.offsets.to_numpy()-g.offsets[0].as_py()
            bs=np.diff(np.r_[0,np.cumsum(g.flatten().field('decode_request_count').to_numpy(),dtype=np.int64)][off])
            sel=(t.to_numpy()>=LO)&(t.to_numpy()<HI)&(bs>0)
            if not sel.any():continue
            times=dt.to_numpy()[sel];parts=fold.fold(plan,slot.flatten().to_numpy().reshape(len(t),-1)[sel])
            np.testing.assert_allclose(parts.sum(axis=1),times,rtol=1e-5,atol=.005)
            batch=bs[sel]
            for n in np.unique(batch):
                ix=batch==n;totals[int(n)]+=np.r_[ix.sum(),times[ix].sum(dtype=float),parts[ix].sum(0)]
    with out.open('w') as f:
        w=csv.DictWriter(f,fieldnames=['trace','layout','ep','k','concurrency','status','batch','samples','step_ms']+[g+'_ms' for g in GROUPS])
        w.writeheader()
        for n,z in sorted(totals.items()):
            w.writerow({**{k:r[k] for k in ['trace','layout','ep','k','concurrency','status']},'batch':n,'samples':int(z[0]),'step_ms':z[1]/z[0],**dict(zip([g+'_ms' for g in GROUPS],z[2:]/z[0]))})

def export():
    versions={}
    for ver in ['corrected','corrected_grid']+[f'corrected_repair{i}' for i in range(1,4)]:
        for p in (D/ver).glob('*/*/metrics.json'):versions[p.parent.parent.name,p.parent.name]=p
    work=[(p,json.loads(p.read_text())) for p in versions.values()]
    missing=[(p,r) for p,r in work if not r['decode_step_samples']]
    with ProcessPoolExecutor(3) as pool:list(pool.map(one,missing))
    rows=[]
    for p,r in missing:
        with p.with_name('mixed_batch.csv').open() as fh:rows.extend(csv.DictReader(fh))
    write('mixed_step_by_batch.csv',rows)
if __name__=='__main__':export()
