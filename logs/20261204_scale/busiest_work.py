"""Sample true-width top-4 routing, then preserve its typical busiest rank on an eight-rank rig."""
import csv,json
import numpy as np
from prepare import D

def apport(heights,total):
    heights=np.asarray(heights,dtype=float)
    if not heights.sum():heights=np.ones(len(heights))
    exact=heights*(total/heights.sum())
    n=np.floor(exact).astype(int)
    n[np.argsort(-(exact-n),kind='stable')[:total-n.sum()]]+=1
    return n

def route(rng,ep,t):
    # Rejection of an entire tuple produces four uniform distinct experts.
    ids=rng.integers(384,size=(ep*t,4),dtype=np.int32)
    while True:
        dup=((ids[:,0]==ids[:,1])|(ids[:,0]==ids[:,2])|(ids[:,0]==ids[:,3])|
             (ids[:,1]==ids[:,2])|(ids[:,1]==ids[:,3])|(ids[:,2]==ids[:,3]))
        if not dup.any():break
        ids[dup]=rng.integers(384,size=(int(dup.sum()),4),dtype=np.int32)
    return np.bincount(ids.ravel(),minlength=384).reshape(ep,-1)
src=json.loads((D/'gpu_work.json').read_text())
unit=src['units'][0];base=unit['specs'][0];work=[];stats=[]
for ep in (8,16,32,64):
    local=384//ep
    for t in (1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192):
        rng=np.random.default_rng([73,ep,t]);n=512 if t<=256 else 192
        candidates=[];samples=[]
        for i in range(n):
            h=route(rng,ep,t)
            load=h.sum(1)
            # Uniform random tie-break among ranks receiving the largest row count.
            rank=rng.choice(np.flatnonzero(load==load.max()))
            s=np.sort(h[rank])[::-1];samples.append(s)
            candidates.append((h,rank))
        samples=np.asarray(samples);expected=samples.mean(0)
        target=round(expected.sum())
        ix=min(range(n),key=lambda i:(abs(samples[i].sum()-target),np.abs(samples[i]-expected).sum()))
        h,rank=candidates[ix];busy=h[rank];others=np.delete(h,rank,axis=0)
        if ep==8:
            reduced=others
        else:
            # Choose seven strata of the true remaining-rank load distribution;
            # only their counts are apportioned to fit the eight physical sources.
            ids=np.argsort(others.sum(1),kind='stable')[[int((j+.5)*len(others)/7) for j in range(7)]]
            selected=others[ids];rows=apport(selected.sum(1),32*t-busy.sum())
            for i in np.flatnonzero(rows>busy.sum()):
                while rows[i]>busy.sum():
                    j=rows.argmin();rows[i]-=1;rows[j]+=1
            reduced=np.array([apport(v,nr) for v,nr in zip(selected,rows)])
        hist=np.vstack([busy,reduced]);assert hist.sum()==32*t and hist.sum(1).max()==busy.sum()
        assert hist.max()<=8*t and abs(busy.sum()-expected.sum())<=1
        work.append(dict(base,num_experts=8*local,num_tokens=t,per_slot_rows=hist.ravel().tolist()))
        stats.append(dict(ep=ep,tokens=t,draws=n,mean_routed_rows=4*t,true_expected_max=expected.sum(),
            true_max_standard_error=samples.sum(1).std(ddof=1)/np.sqrt(n),proxy_busiest_rows=int(busy.sum()),
            expected_ranked_slot_rows=json.dumps(np.round(expected,3).tolist()),proxy_ranked_slot_rows=json.dumps(samples[ix].tolist()),
            expected_active_slots=(samples>0).sum(1).mean(),proxy_active_slots=int((busy>0).sum()),
            actual_rig_ep=8,proxy_experts=8*local,status='ESTIMATED' if ep>8 else 'EP8_CONTROL'))
unit['specs']=work
(D/'busiest_work.json').write_text(json.dumps(src))
with (D/'busiest_shapes.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
print('generated',len(work),'cold-L2 shapes',flush=True)
