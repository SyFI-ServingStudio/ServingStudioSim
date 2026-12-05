"""Proxy occupancy and an independent ideal-uniform real-width routing diagnostic."""
import csv,json
import numpy as np
from prepare import D
work=json.loads((D/'gpu_work.json').read_text())['units'][0]['specs']
rng=np.random.default_rng(73)
rows=[]
for ep in [8,16,32,64]:
    for t in [1,2,4,8,16,32,64,128]:
        e=384*8//ep
        s=next(s for s in work if s['num_experts']==e and s['num_tokens']==t)
        h=np.array(s['per_slot_rows']).reshape(8,-1)
        # Four independent uniform distinct ids per token (rejection of colliding rows).
        samples=[]
        for rep in range(256):
            ids=rng.integers(384,size=(t*ep,4))
            while True:
                dup=(np.diff(np.sort(ids,axis=1),axis=1)==0).any(axis=1)
                if not np.any(dup):break
                ids[dup]=rng.integers(384,size=(dup.sum(),4))
            counts=np.bincount(ids.ravel(),minlength=384).reshape(ep,-1)
            samples.append([np.count_nonzero(counts,axis=1).mean(),np.count_nonzero(counts,axis=1).max(),counts.sum(axis=1).max()])
        m=np.mean(samples,axis=0)
        rows.append(dict(ep=ep,tokens=t,proxy_experts=e,local_experts=384//ep,mean_rows_per_expert=4*t*ep/384,
            proxy_avg_active=np.count_nonzero(h,axis=1).mean(),proxy_max_active=np.count_nonzero(h,axis=1).max(),
            proxy_max_routed_rows=h.sum(axis=1).max(),uniform_true_width_mean_active=m[0],
            uniform_true_width_mean_max_active=m[1],uniform_true_width_mean_max_routed_rows=m[2],samples=len(samples),status='ESTIMATED' if ep>8 else 'EP8_SIM'))
with (D/'routing.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
