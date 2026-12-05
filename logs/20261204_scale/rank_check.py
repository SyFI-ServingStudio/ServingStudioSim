"""Independently fold selected leaves through the original synchronization tree."""
import json,re
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from prepare import D,TPL
from rank_wait import plan,evaluate
from summarize import write
def projected_tree(sec,arr):
    slots=sec['slots']
    use=[any(k in s['name'] for k in ['.attn.','.draft.','.aux_gather.']) for s in slots]
    zeros=np.zeros(len(arr))
    def visit(i):
        kind,node=next(iter(sec['nodes'][i].items()))
        if kind=='Leaf':return arr[:,node] if use[node] else zeros
        ch=[visit(j) for j in range(node['children']['start'],node['children']['end'])]
        if kind=='Max':return np.maximum.reduce(ch)
        v=np.sum(ch,axis=0,dtype=float)
        return v*node['n'] if kind=='Scale' else v
    return visit(0)
def main():
    rows=[]
    for ep in (8,16,32,64):
        for l,tp in TPL.items():
            for k in [0,8]:
                base=D/('baseline' if ep==8 else 'corrected')/'agentx'
                paths=[p for p in base.glob(f'{l}_ep{ep}_full_k{k}_c*/success')]
                if not paths:continue
                p=max(paths,key=lambda p:int(p.parent.name.rsplit('_c',1)[1]))
                raw=p.parent/'raw';sec=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]
                stages=plan(sec,ep,tp);worst=0.;count=0
                pf=pq.ParquetFile(next((raw/'cost_log').glob('*')))
                for i,b in enumerate(pf.iter_batches(columns=['slot_time_ms'],batch_size=8)):
                    if i not in [0,3,8,18]:continue
                    x=b.column(0).flatten().to_numpy().reshape(len(b),-1)
                    exact=projected_tree(sec,x);measured=evaluate(x,stages,ep,tp)[:,2]
                    e=float(np.max(np.abs(exact-measured)));worst=max(e,worst);count+=len(x)
                    assert e<.005,(ep,l,k,e)
                    if i==18:break
                rows.append(dict(ep=ep,layout=l,k=k,run=p.parent.name,checked_steps=count,max_abs_ms=worst))
    write('rank_critical_check.csv',rows)
if __name__=='__main__':main()
