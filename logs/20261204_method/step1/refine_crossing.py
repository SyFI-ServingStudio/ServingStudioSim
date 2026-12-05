"""Refine adjacent measured loads around the first upward one-second crossing."""
import argparse
import numpy as np
import pyarrow.parquet as pq
from wave import D,make,rolling
from reduce import LO,HI
def measured(r):
    a=pq.read_table(r/'raw/request_slo.parquet',columns=['arrival_time_ms','ttft_ms','completed'])
    start,t,done=(a[k].to_numpy() for k in a.column_names);end=start+t;sample=t[done&(end>=LO)&(end<HI)]
    return sample.mean()/1000 if len(sample) else np.nan
def main():
    p=argparse.ArgumentParser();p.add_argument('layouts');p.add_argument('--rounds',type=int,default=3);p.add_argument('--campaign',default='production');a=p.parse_args()
    for _ in range(a.rounds):
        tasks=[]
        for l in a.layouts.split(','):
            for t in ['agentx','v31']:
                path=D/'runs_verified'/a.campaign
                rows=sorted((int(f.parent.name.rsplit('_c',1)[1]),measured(f.parent)) for f in path.glob(f'{t}_{l}_c*/success'))
                bracket=next(((u,v) for u,v in zip(rows,rows[1:]) if u[1]<=1<=v[1]),None)
                if not bracket:continue
                (lo,x),(hi,y)=bracket
                if hi-lo<2 or abs(x-1)<.005 or abs(y-1)<.005:continue
                est=round(lo+(hi-lo)*(1-x)/(y-x))
                trials=sorted({min(hi-1,max(lo+1,est)),(lo+hi)//2})
                src=D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv')
                for c in trials:tasks.append(make(t,l,c,a.campaign,src,10800000))
        if not tasks:return
        rolling(tasks)
if __name__=='__main__':main()
