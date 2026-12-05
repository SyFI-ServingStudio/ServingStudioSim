"""Reduce curves on their nondominated per-GPU output-token envelope, with adjacent-point interpolation."""
import csv,json,math,os,tempfile
from collections import defaultdict
from pathlib import Path
from prepare import D,S

def write(name,rows):
    if not rows: return
    with tempfile.NamedTemporaryFile(mode='w',dir=D,delete=False) as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    os.chmod(f.name,0o664)
    os.replace(f.name,D/name)

def summarize(family="corrected", export=True, common=None):
    prefix="" if family=="corrected" else "before_"
    repair="corrected_repair" if family=="corrected" else "repair"
    versions={}
    for version in [family,'corrected_grid' if family=='corrected' else 'before_grid']+[repair+str(i) for i in range(1,4)]:
        for p in sorted((D/version).glob('*/*/metrics.json')):
            versions[p.parent.parent.name,p.parent.name]=p
    points=[json.loads(p.read_text()) for p in versions.values()]
    if export:
        from details import evidence
        for r,p in zip(points,versions.values()):
            r.update(evidence(p,p.parents[2].name))
    if common is not None:
        points=[r for r in points if (r['trace'],r['layout'],r['ep'],r['k'],r['concurrency']) in common]
    single=[]
    for p in csv.DictReader((S/'points.csv').open()):
        if p['layout']!='owner_g8' or p['cohort']!='full': continue
        r={}
        for k,v in p.items():
            try:r[k]=float(v)
            except ValueError:r[k]=v
        r.update(ep=8,k=int(r['k']),concurrency=int(r['concurrency']),status='EP8_SIM',
                 draft_fits=r['k']==0 or r['concurrency']<=64,supply_ok=True)
        if export:
            file=D/'coverage_runs/step2'/r['trace']/f"owner_g8_full_k{r['k']}_c{r['concurrency']}.json"
            if file.exists():
                cv=json.loads(file.read_text());r.update(coverage_label=cv['coverage_label'],max_logged_moe_rows=cv['moe_input_t_max'])
        single.append(r)
    grouped=defaultdict(list)
    for r in points+single:
        grouped[r['trace'],r['layout'],r['ep'],r['k']].append(r)
    frontier=[];cross=[];knees=[]
    for (t,l,ep,k),rows in sorted(grouped.items()):
        ident=dict(trace=t,layout=l,ep=ep,k=k,status=rows[0]['status'])
        eligible=[r for r in rows if r['supply_ok'] and r['draft_fits'] and r['user_tok_s']]
        env=[];best=-1
        for r in sorted(eligible,key=lambda r:(-r['user_tok_s'],-r['out_tok_s_gpu'])):
            if r['out_tok_s_gpu']>best:
                best=r['out_tok_s_gpu'];env.append(r);frontier.append(r)
        if not env: continue
        mincost=min(r['usd_1k_req'] for r in eligible)
        knee=max((r for r in eligible if r['usd_1k_req']<=1.1*mincost),key=lambda r:r['user_tok_s'])
        knees.append({**ident,**{q:knee[q] for q in ('concurrency','user_tok_s','req_s_gpu','out_tok_s_gpu','logical_tok_s_gpu','usd_1k_req')}})
        floor100=[r for r in eligible if r['user_tok_s']>=100]
        if floor100:
            v=max(floor100,key=lambda r:r['out_tok_s_gpu'])
            ident.update(best_ge100_output=v['out_tok_s_gpu'],best_ge100_total=v['logical_tok_s_gpu'],
                         best_ge100_user=v['user_tok_s'],best_ge100_c=v['concurrency'],best_ge100_req_s_gpu=v['req_s_gpu'],best_ge100_usd_1k_req=v['usd_1k_req'])
        pair=next(((a,b) for a,b in zip(env,env[1:]) if a['user_tok_s']>=100>=b['user_tok_s']),None)
        if not pair:
            cross.append({**ident,'reach':'below_100' if env[0]['user_tok_s']<100 else 'all_frontier_above_100','c_fast':None,'c_slow':None})
            continue
        a,b=pair
        w=(a['user_tok_s']-100)/(a['user_tok_s']-b['user_tok_s'])
        z={**ident,'reach':'bracket','c_fast':a['concurrency'],'c_slow':b['concurrency'],'speed_fast':a['user_tok_s'],'speed_slow':b['user_tok_s'],'weight_slow':w}
        for q in ('out_tok_s_gpu','logical_tok_s_gpu','req_s_gpu'):
            z[q]=(1-w)*a[q]+w*b[q]
        if export:
            for tag,rec in [('fast',a),('slow',b)]:
                z['coverage_'+tag]=rec.get('coverage_label','EP8_STEP2')
                z['moe_max_t_'+tag]=rec.get('max_logged_moe_rows')
                z['raw_family_'+tag]=rec.get('raw_family','step2')
        z.update(usd_1k_req=(4000/3600)/z['req_s_gpu'],gpu_ms_output=1000/z['out_tok_s_gpu'],fraction_1589=z['out_tok_s_gpu']/1589)
        cross.append(z)
    if not export:return points,cross,knees
    write(prefix+'points.csv',points)
    write(prefix+'frontiers.csv',frontier)
    write(prefix+'at100.csv',cross)
    write(prefix+'knees.csv',knees)
    files=[p.with_name('batch.csv') for p in versions.values()]
    if files:
        with (D/(prefix+'step_by_batch.csv')).open('w') as out:
            first=True
            for p in files:
                with p.open() as f:
                    head=next(f,'')
                    if first and head: out.write(head);first=False
                    for line in f:out.write(line)
    return points,cross,knees
if __name__=='__main__': summarize()
