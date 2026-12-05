"""Trace per-token differences to concrete L1 kinds and their normalized work at the compared operating points."""
import csv,json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from reduce import D,LO,HI,write
from ledger import matrix,weights,category,times_and_tokens,GROUPS
from budget_metrics import cached
def compute(root,packed):
    raw=root/'raw';files=sorted((raw/'cost_log').glob('*'))
    if packed:tokens=json.loads((root/'packed-cost.json').read_text())['metrics']['executed_tokens']
    else:tokens=times_and_tokens(root)[:,2].sum()
    scale=(1 if packed else 8/len(files))/tokens;agg=defaultdict(lambda:np.zeros(3))
    for f in files:
        m=json.loads((raw/'cost_manifest'/(f.stem+'.json')).read_text())['sections'][0];co=weights(m).sum(axis=1)
        keys=[(category(s),s['kind']) for s in m['slots']];sums=np.zeros((len(co),3))
        for b in pq.ParquetFile(f).iter_batches(batch_size=256,columns=['wall_start_ms','total_time_ms','slot_time_ms','slot_flops','slot_bytes']):
            start,ms=b[0].to_numpy(),b[1].to_numpy()
            frac=np.ones(len(start)) if packed else np.divide(np.maximum(0,np.minimum(HI,start+ms)-np.maximum(LO,start)),ms,out=np.zeros_like(ms),where=ms>0)
            if not frac.any():continue
            for j in range(3):sums[:,j]+=(matrix(b[j+2])*frac[:,None]).sum(axis=0)*co
        for k,total in zip(keys,sums):agg[k]+=total*scale
    return {g+'|'+k:[v[0]*1000,v[1]/1e9,v[2]/1e6] for (g,k),v in agg.items() if v[0]>0}
def main():
    records=[];tables=[];normal=list(csv.DictReader((D/'operating_points.csv').open()));ideal=list(csv.DictReader((D/'ideal_points.csv').open()))
    jobs=set()
    def path(r,c):
        if r['layout']=='ideal':return D/'ideal_reference/packed/ideal'/f"{r['trace']}_virtual_c{c}"
        return D/'runs_verified/production'/f"{r['trace']}_{r['layout']}_c{c}"
    for r in [*normal,*ideal]:
        for k in ('c_lo','c_hi'):jobs.add((path(r,r[k]),r['layout']=='ideal'))
    def worker(job):
        p,packed=job
        if packed:return compute(p,True)
        return cached(p,'sanity-block-v1.json',lambda run:compute(run,False))
    jobs=sorted(jobs)
    with ThreadPoolExecutor(5) as pool:results=dict(zip(jobs,pool.map(worker,jobs)))
    for r in [*normal,*ideal]:
        flag=r['layout']=='ideal';w=float(r['weight_hi']);a,b=(results[path(r,r[k]),flag] for k in ('c_lo','c_hi'))
        for name in sorted(a.keys()|b.keys()):
            v=np.array(a.get(name,[0.]*3))*(1-w)+np.array(b.get(name,[0.]*3))*w
            g,k=name.split('|');records.append(dict(trace=r['trace'],layout=r['layout'],point=r['point'],block=g,kind=k,
                gpu_s_1M=v[0],gflop_per_token=v[1],MB_per_token=v[2],effective_tflops=v[1]/v[0]*1000 if v[0] else ''))
    write('ideal_kernel_evidence.csv',records)
    sums=defaultdict(lambda:np.zeros(3));bykind=defaultdict(dict)
    for r in records:
        key=r['trace'],r['layout'],r['point']=='TTFT 1 s',r['block']
        sums[key]+=np.array([r['gpu_s_1M'],r['gflop_per_token'],r['MB_per_token']]);bykind[key][r['kind']]=r['gpu_s_1M']
    for (t,l,low,k),v in sorted(sums.items()):
        if l=='ideal':continue
        a=sums.get((t,'ideal',low,k),np.zeros(3));delta=a[0]-v[0]
        if delta<=max(.05,v[0]*.01):continue
        ik=bykind[t,'ideal',low,k];rk=bykind[t,l,low,k]; contrib=sorted(((u,ik.get(u,0)-rk.get(u,0)) for u in ik.keys()|rk.keys()),key=lambda x:-x[1])
        tables.append(dict(trace=t,layout=l,point='TTFT 1 s' if low else 'saturation',block=k,ideal_gpu_s=a[0],real_gpu_s=v[0],delta=delta,
            ideal_gflop_per_token=a[1],real_gflop_per_token=v[1],ideal_MB_per_token=a[2],real_MB_per_token=v[2],top_kind=contrib[0][0],
            top_delta=contrib[0][1],ideal_effective_tflops=a[1]*1000/a[0],real_effective_tflops=v[1]*1000/v[0]))
    write('ideal_exceptions.csv',tables)
if __name__=='__main__':main()
