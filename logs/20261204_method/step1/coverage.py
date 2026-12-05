"""Time-weighted coverage and observed batch shapes at the selected operating points."""
import csv,json
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from reduce import D,LO,HI,write
from ledger import weights,matrix,GROUPS
def audit(run):
    raw=run/'raw';files=sorted((raw/'cost_log').glob('*.parquet'))
    group_extrap=np.zeros(len(GROUPS));share=np.zeros(4); sizes=[];prefixes=[];chunks=[]
    for j,file in enumerate(files):
        s=json.loads((raw/'cost_manifest'/(file.stem+'.json')).read_text())['sections'][0]
        mat=weights(s);coeff=mat.sum(axis=1)
        cols=['wall_start_ms','total_time_ms','slot_time_ms','slot_coverage']
        if not j:cols.append('groups')
        for b in pq.ParquetFile(file).iter_batches(batch_size=512,columns=cols):
            a,ms=[b[k].to_numpy() for k in range(2)]
            overlap=np.maximum(0,np.minimum(HI,a+ms)-np.maximum(LO,a))
            if not overlap.any():continue
            frac=np.divide(overlap,ms,out=np.zeros_like(overlap),where=ms>0)
            tm=matrix(b[2])*coeff*frac[:,None];flags=matrix(b[3])
            group_extrap+=(matrix(b[2])*frac[:,None]*((flags&1)!=0)).sum(axis=0)@mat
            share[0]+=tm.sum()
            for i in range(3):share[i+1]+=tm[(flags & (1<<i))!=0].sum()
            if j:continue
            selected=b[4].filter(overlap>0)
            groups=selected.flatten()
            sizes.extend(np.add.reduceat(groups.field('prefill_tokens').to_numpy(),selected.offsets.to_numpy()[:-1]))
            prefixes.extend(groups.field('prefill_prefix_lens').flatten().to_numpy())
            chunks.extend(groups.field('prefill_append_lens').flatten().to_numpy())
    out={k:100*n/share[0] for k,n in zip(['extrapolated_kernel_gpu_pct','jit_kernel_gpu_pct','uncovered_kernel_gpu_pct'],share[1:])}
    out.update({f"extrap_{k}_pct":100*v/share[0] for k,v in zip(GROUPS,group_extrap)})
    for key,vals in [('batch_new_rows',sizes),('chunk_new_rows',chunks),('chunk_prefix',prefixes)]:
        if len(vals):out.update({key+'_'+q:float(v) for q,v in zip(('p10','p50','p90'),np.quantile(vals,[.1,.5,.9]))})
    from calibrated_coverage import calc
    out.update(calc(run))
    return out
def main():
    ops=list(csv.DictReader((D/'operating_points.csv').open()))
    tasks={(r['trace'],r['layout'],int(c)) for r in ops for c in [r['c_lo'],r['c_hi']]}
    def task(x):
        t,l,c=x;run=D/'runs_verified/production'/f'{t}_{l}_c{c}';cache=run/'coverage.json'
        if not cache.exists() or 'analytic_candidate_gpu_pct' not in json.loads(cache.read_text()):cache.write_text(json.dumps(audit(run)))
        return dict(trace=t,layout=l,c=c,**json.loads(cache.read_text()))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(task,sorted(tasks)))
    write('coverage_and_geometry.csv',rows)
if __name__=='__main__':main()
