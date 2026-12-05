"""Uniform top-4 without replacement per verify row. Count distinct routed experts per EP rank."""
import csv
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
rng=np.random.default_rng(73)
rows=[]
for k in [0,8]:
    for batch in [1,2,4,8,16,32,64]:
        n=batch*(k+1)
        samples=[]
        for _ in range(96):
            ids=np.empty((256,n,4), dtype=int)
            for j in range(4):
                x=rng.integers(384,size=(256,n))
                dup=(ids[:,:,:j]==x[:,:,None]).any(axis=2)
                while dup.any():
                    x[dup]=rng.integers(384,size=dup.sum())
                    dup=(ids[:,:,:j]==x[:,:,None]).any(axis=2)
                ids[:,:,j]=x
            used=np.zeros((256,384), dtype=bool)
            np.put_along_axis(used,ids.reshape(256,-1),True,axis=1)
            by_rank=used.reshape(256,8,48).sum(axis=2)
            samples.append(np.column_stack((by_rank.mean(axis=1),by_rank.max(axis=1))))
        mean,busy=np.concatenate(samples).T
        exact=48*(1-(1-4/384)**n)
        assert abs(exact-mean.mean())<0.035
        rows.append(dict(k=k,batch=batch,verify_rows=n,trials=len(busy),mean_rank_experts=mean.mean(),analytic_mean=exact,
            busiest_rank_experts=busy.mean(),busiest_p90=np.percentile(busy,90),busiest_to_mean=busy.mean()/mean.mean(),
            busiest_se=busy.std(ddof=1)/len(busy)**.5))
with (D/'experts.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
