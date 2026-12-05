"""Export every replay, proxy, and network cost with provenance, including all EP8 errors."""
import csv
import sqlite3
import numpy as np
from overlap_reduce import estimate
from pathlib import Path

D=Path(__file__).resolve().parent
X=D.parents[2]/'m4-explore/x-megamoe'
def rows(path):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        return {(e,t,h):ms for e,t,h,ms in db.execute('select num_experts,num_tokens,per_slot_rows,time_ms from mega_moe where hidden_size=7168 and ep_size=8 and top_k=4')}
ref=rows(X/'results/b200/db/mega_moe.db')
data=rows(D/'gpu/db/mega_moe.db')
assert len(ref)==55 and set(ref)<=data.keys()
ab=estimate()
with (D/'kernel_curves.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['ep','tokens','proxy_experts','local_ms','rdma_ms','exposed_share','nvlink_increment_ms','modeled_ms','original_ms','replay_pct','status'])
    for (e,t,h),ms in sorted(data.items(),key=lambda x:(-x[0][0],x[0][1])):
        ep=8*384//e
        net=0.0  # all ranks in one NVL72 NVLink5 domain
        baseline=ref.get((e,t,h))
        a=[r for r in ab if r['ep']==ep]
        # Hold endpoint fractions outside the ablation grid; the measured
        # local fused time still varies over the full token axis.
        fraction=float(np.interp(t,[r['tokens'] for r in a],[r['exposure_fraction'] for r in a])) if a else 0.
        extra=ms*fraction*(((ep-1)/ep)/(7/8)-1)
        w.writerow([ep,t,e,ms,net,fraction,extra,ms+extra,baseline,100*(ms/baseline-1) if baseline else None,'MEASURED_EP8' if ep==8 else 'ESTIMATED'])
    assert len(data)==97
