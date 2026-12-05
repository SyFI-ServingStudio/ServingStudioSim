"""Pair deployment costs with the method's one-device reference by trace and operating point."""
import csv,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from budget_metrics import cached
from reduce import D,LO,HI,write
from ledger import GROUPS,category,matrix,weights,times_and_tokens
from ideal import cost
PARTS=['attention worklet','dense MLP','routed MoE','prologue and output','standalone communication','other worklets']
EXPOSED=['rank_wait','stage_bubble','pipe_transfer_only','idle']
def part(s):
    name=s['name']
    if category(s)=='collectives':return PARTS[4]
    if category(s)=='MoE':return PARTS[2]
    if '.attn.' in name or '.attention.' in name:return PARTS[0]
    if 'mlp' in name:return PARTS[1]
    if any(n in name for n in ('prologue','epilogue','embed','final_norm','lm_head','sample')):return PARTS[3]
    return PARTS[5]
def worklet(run):
    ideal='_virtual_' in run.name
    tokens=cost(run)['executed_tokens'] if ideal else times_and_tokens(run)[:,2].sum()
    files=sorted((run/'raw/cost_log').glob('*'));sums=np.zeros(len(PARTS))
    for f in files:
        manifest=json.loads((run/'raw/cost_manifest'/(f.stem+'.json')).read_text())['sections'][0]
        coef=weights(manifest).sum(axis=1)
        groups=np.array([PARTS.index(part(s)) for s in manifest['slots']])
        for b in pq.ParquetFile(f).iter_batches(batch_size=512,columns=['wall_start_ms','total_time_ms','slot_time_ms']):
            t,ms=b[0].to_numpy(),b[1].to_numpy()
            factor=(.125 if ideal else 1.)
            wall=ms*factor
            occupied=np.maximum(0,np.minimum(HI,t+wall)-np.maximum(LO,t))
            if not occupied.any():continue
            frac=np.divide(occupied,wall,out=np.zeros_like(wall),where=wall>0)
            weighted=(matrix(b[2])*frac[:,None]).sum(axis=0)*coef*factor
            sums+=np.bincount(groups,weights=weighted,minlength=len(PARTS))
    return dict(zip(PARTS,sums*(8000/tokens/len(files))))
def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def main():
    ideal=read('ideal_points');normal=read('decomposition_and_tiers')
    data=ideal+normal;tasks=set()
    def path(row,c):
        t,l=row['trace'],row['layout']
        return D/'runs_verified'/('ideal' if l=='ideal' else 'production')/f"{t}_{'virtual' if l=='ideal' else l}_c{c}"
    for row in data:
        for k in ['c_lo','c_hi']:tasks.add(path(row,row[k]))
    tasks=sorted(tasks)
    with ThreadPoolExecutor(5) as pool:
        costs=dict(zip(tasks,pool.map(lambda run:cached(run,'worklet-ideal-v1.json',worklet),tasks)))
    rows=[]
    for row in data:
        w=float(row['weight_hi']);a,b=[costs[path(row,row[k])] for k in ('c_lo','c_hi')]
        idealrow=next((v for v in ideal if v['trace']==row['trace'] and (row['point']=='TTFT 1 s')==(v['point']=='TTFT 1 s')),None)
        if idealrow is None:continue
        out={k:row[k] for k in ('trace','layout','point','c_lo','c_hi','weight_hi')}
        out.update({k:float(row[k]) for k in [*GROUPS,*EXPOSED,'total']})
        out.update({k:float(row[k]) if row['layout']=='ideal' and row.get(k) else a[k]*(1-w)+b[k]*w for k in PARTS})
        assert abs(sum(out[k] for k in [*PARTS,*EXPOSED])-out['total'])<max(.02,out['total']*.00002),out
        rows.append(out)
    for r in rows:
        idealrow=next(v for v in rows if v['layout']=='ideal' and v['trace']==r['trace'] and (v['point']=='TTFT 1 s')==(r['point']=='TTFT 1 s'))
        r.update({'delta_'+k:r[k]-idealrow[k] for k in GROUPS+PARTS+EXPOSED+['total']})
    write('ideal_comparison.csv',rows)
if __name__=='__main__':main()
