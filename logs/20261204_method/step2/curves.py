"""Pareto envelopes on the measured grid and a reproducible price–speed knee."""
import csv
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):
    out=[]
    for r in csv.DictReader((D/name).open()):
        for k,v in list(r.items()):
            if not v:r[k]=None;continue
            try:r[k]=float(v) if '.' in v or 'e' in v.lower() else int(v)
            except ValueError:pass
        out.append(r)
    return out
def write(name,rows):
    with (D/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
def frontier(rows,y):
    best=-1
    ans=[]
    for r in sorted(rows,key=lambda r:(-r['user_tok_s'],-r[y])):
        if r[y]>best:
            ans.append(r);best=r[y]
    return ans
def main():
    pts=read('points.csv')
    reserve=read('reserve_points.csv') if (D/'reserve_points.csv').exists() else []
    for r in reserve:r['layout']='owner_g8_reserved'
    pts=pts+reserve
    buckets=defaultdict(list)
    splits=read('step_by_batch.csv')
    if reserve:
        other=read('reserve_step_by_batch.csv')
        for r in other:r['layout']='owner_g8_reserved'
        splits+=other
    for r in splits:
        buckets[tuple(r[x] for x in ('trace','cohort','layout','k','concurrency'))].append(r)
    groups=defaultdict(list)
    for r in pts:
        key=tuple(r[x] for x in ('trace','cohort','layout','k','concurrency'))
        parts=buckets[key]; count=sum(x['samples'] for x in parts)
        r['batch_mean']=sum(x['samples']*x['batch'] for x in parts)/count if count else None
        r['batch_max_sampled']=max((x['batch'] for x in parts),default=None)
        for col in ('step_ms','moe_ms','dense_gemm_ms','attention_ms','indexer_ms','draft_ms','comm_ms','other_ms','prefix_read_ms'):
            r[col]=sum(x['samples']*x[col] for x in parts)/count if count else None
        if r['user_tok_s'] is not None:groups[key[:2]].append(r)
    envelope=[];markers=[]
    for (t,h),valid in groups.items():
        for metric in ['req_s_gpu','logical_tok_s_gpu','out_tok_s_gpu']:
            for r in frontier([r for r in valid if r['layout']!='owner_g8_reserved'],metric):
                envelope.append(dict(trace=t,cohort=h,metric=metric,layout=r['layout'],k=r['k'],concurrency=r['concurrency'],speed=r['user_tok_s'],value=r[metric]))
        for label,pool in [('nominal',[r for r in valid if r['layout']!='owner_g8_reserved']),('draft_reserve', [r for r in valid if r['k']==0 or r['concurrency']<={'owner_g8_reserved':256,'owner_g8':64,'tp8':64,'owner_g4':32,'dp8':8}[r['layout']]])]:
            low=min(r['usd_1k_req'] for r in pool)
            knee=max((r for r in pool if r['usd_1k_req']<=low*1.1),key=lambda r:r['user_tok_s'])
            markers.append(dict(trace=t,cohort=h,scope=label,layout=knee['layout'],k=knee['k'],concurrency=knee['concurrency'],user_tok_s=knee['user_tok_s'],usd_1k_req=knee['usd_1k_req'],min_usd=low))
    write('points.csv',[r for r in pts if r['layout']!='owner_g8_reserved']);
    if reserve:write('reserve_points.csv',reserve)
    write('envelopes.csv',envelope);write('knees.csv',markers)
if __name__=='__main__':main()
