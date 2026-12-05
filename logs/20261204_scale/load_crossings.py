"""Distinguish an equality crossing from a speed SLO when throughput is nonmonotone."""
from collections import defaultdict
from summarize import summarize,write

def crosses(points):
    groups=defaultdict(list)
    for r in points:
        if r['supply_ok'] and r['draft_fits'] and r['user_tok_s']:
            groups[r['trace'],r['layout'],r['ep'],r['k']].append(r)
    out=[]
    for (tr,l,ep,k),rows in groups.items():
        pairs=[]
        rows.sort(key=lambda r:r['concurrency'])
        for a,b in zip(rows,rows[1:]):
            if not a['user_tok_s']>=100>=b['user_tok_s'] or a['user_tok_s']==b['user_tok_s']:continue
            w=(a['user_tok_s']-100)/(a['user_tok_s']-b['user_tok_s'])
            z=dict(trace=tr,layout=l,ep=ep,k=k,status='ESTIMATED',c_fast=a['concurrency'],c_slow=b['concurrency'],
                   speed_fast=a['user_tok_s'],speed_slow=b['user_tok_s'],weight_slow=w,
                   coverage_fast=a.get('coverage_label'),coverage_slow=b.get('coverage_label'))
            for col in ('out_tok_s_gpu','logical_tok_s_gpu','req_s_gpu'):
                z[col]=(1-w)*a[col]+w*b[col]
            z['usd_1k_req']=(4000/3600)/z['req_s_gpu'];pairs.append(z)
        if pairs:
            best=max(pairs,key=lambda p:p['out_tok_s_gpu']);best['crossing_count']=len(pairs);out.append(best)
    return out
def export():
    combined={}
    for fam,prefix in [('runs','before_'),('corrected','')]:
        pts,_,_=summarize(fam,True)
        result=crosses(pts);write(prefix+'load_at100.csv',result)
        for r in result:
            key=tuple(r[k] for k in ['trace','layout','ep','k'])
            z=combined.setdefault(key,{k:r[k] for k in ['trace','layout','ep','k','status']})
            tag='before_' if prefix else 'after_'
            for col in ['c_fast','c_slow','speed_fast','speed_slow','out_tok_s_gpu','logical_tok_s_gpu','usd_1k_req']:
                z[tag+col]=r[col]
    for z in combined.values():
        a,b=z.get('before_out_tok_s_gpu'),z.get('after_out_tok_s_gpu')
        z['output_change_pct']=100*(b/a-1) if a and b else None
    write('load_crossing_changes.csv',list(combined.values()))
if __name__=='__main__':export()
