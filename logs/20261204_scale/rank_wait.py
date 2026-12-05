"""Reconstruct per-rank work from every logged branch, before DP and owner Max reductions."""
import csv,json,os,re,sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from prepare import D,S,TPL
LO,HI=3600000.,10800000.

def plan(sec,ep,tp):
    scales={}
    def walk(i,w):
        kind,node=next(iter(sec['nodes'][i].items()))
        if kind=='Leaf':
            scales[node]=w;return
        if kind=='Scale':w*=node['n']
        for child in range(node['children']['start'],node['children']['end']):walk(child,w)
    walk(0,1)
    # At each synchronization, shared TP operations carry one value per
    # projection group; the owner core carries one value per physical owner.
    names=defaultdict(list)
    for i,s in enumerate(sec['slots']):
        name=s['name']
        if '.attn.' in name or '.draft.' in name or '.aux_gather.' in name:
            names[name].append(i)
    stages=defaultdict(lambda:defaultdict(list))
    for name,ids in names.items():
        m=len(ids)
        assert m in (ep,ep//tp),(name,m,ep,tp)
        assert len({scales[i] for i in ids})==1
        phase=name.split('.')[1]
        stages[phase][m].append((ids,scales[ids[0]]))
    assert {'layer_0','dense_layers','moe_layers'}<=set(stages),stages.keys()
    return {phase:[(np.array([a for a,b in cols]).T,np.array([b for a,b in cols])) for m,cols in parts.items()] for phase,parts in stages.items()}

def evaluate(arr,stages,ep,tp):
    n=len(arr);rank=np.zeros((n,ep));max_sum=np.zeros(n);group_sum=np.zeros(n)
    for parts in stages.values():
        times=np.zeros_like(rank)
        for ids,w in parts:
            # Each source leaf appears once per owner or once per TP group.
            work=np.einsum('brl,l->br',arr[:,ids],w,optimize=False)
            times+=np.repeat(work,ep//ids.shape[0],axis=1)
        rank+=times
        group_max=times.reshape(n,ep//tp,tp).max(axis=2)
        max_sum+=group_max.max(axis=1)
        group_sum+=group_max.mean(axis=1)
    return np.column_stack([rank.max(axis=1),rank.mean(axis=1),max_sum,group_sum])

def reduce_rank(task):
    run,out,trace,layout,ep,k,c,version=task
    raw=run/'raw'
    sec,=[s for s in json.loads(next((raw/'cost_manifest').glob('*.json')).read_text())['sections'] if s['section']=='iter']
    tp=TPL[layout];stages=plan(sec,ep,tp)
    # Stagewise max, then average, includes wait at each modeled barrier.
    totals=np.zeros(5);num=0;pure=0
    for pf in (raw/'cost_log').glob('*.parquet'):
        for b in pq.ParquetFile(pf).iter_batches(columns=['wall_start_ms','groups','total_time_ms','slot_time_ms'],batch_size=192):
            t,g,dt,slot=b.columns
            idx=g.offsets.to_numpy()-g.offsets[0].as_py()
            def grouped(key):return np.diff(np.r_[0,np.cumsum(g.flatten().field(key).to_numpy(),dtype=np.int64)][idx])
            mask=(t.to_numpy()>=LO)&(t.to_numpy()<HI)&(grouped('decode_request_count')>0)
            pure+=int((mask&(grouped('prefill_tokens')==0)).sum())
            if not mask.any():continue
            real=dt.to_numpy()[mask]
            m=evaluate(slot.flatten().to_numpy().reshape(len(t),-1)[mask],stages,ep,tp)
            assert np.all(m[:,2]+.005>=m[:,0]) and np.all(real+.005>=m[:,2])
            totals+=np.r_[m.sum(axis=0),real.sum(dtype=float)];num+=len(real)
    assert num,(run,'no sampled decode iteration in window')
    slow,mean,critical,group,step=totals/num
    r=dict(trace=trace,layout=layout,ep=ep,k=k,concurrency=c,curve=version,status='EP8_SIM' if ep==8 else 'ESTIMATED',samples=num,pure_decode_samples=pure,
        slowest_rank_ms=slow,mean_rank_ms=mean,slowest_to_mean=slow/mean,critical_stages_ms=critical,step_ms=step,
        slowest_minus_mean_step_pct=100*(slow-mean)/step,wait_share_step_pct=100*(critical-mean)/step,
        between_groups_wait_pct=100*(critical-group)/step,within_group_wait_pct=100*(group-mean)/step)
    assert abs(r['wait_share_step_pct']-r['between_groups_wait_pct']-r['within_group_wait_pct'])<1e-7
    out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(r)+'\n')
    return r

def tasks(families):
    out=[]
    for family in families:
        base=S/'runs' if family=='step2' else D/family
        for p in sorted(base.glob('*/*/summary.json')):
            run=p.parent
            m=re.fullmatch(r'(owner_g[48]|tp8|dp8)(?:_ep(\d+))?_full_k([08])_c(\d+)',run.name)
            if not m:continue
            layout,ep,k,c=m.groups();ep=int(ep or 8)
            if not (run/'success').exists() and family!='step2':continue
            if family=='step2' and layout=='dp8':continue # full EP8 DP source stalled, no steady-state steps
            trg=D/'rank_all_steps'/family/run.parent.name/(run.name+'.json')
            out.append((run,trg,run.parent.name,layout,ep,int(k),int(c),family))
    return out
if __name__=='__main__':
    ts=tasks(sys.argv[1:] or ['step2','runs','repair1','repair2','repair3','corrected'])
    with ProcessPoolExecutor(4) as pool:
        for _ in pool.map(reduce_rank,[t for t in ts if not t[1].exists()]):pass
    rows=[json.loads(t[1].read_text()) for t in ts if t[1].exists()]
    from summarize import write
    write('rank_wait.csv',rows)
    print('rank series',len(rows),flush=True)
