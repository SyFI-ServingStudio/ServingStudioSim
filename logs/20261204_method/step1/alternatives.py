from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from reduce import D,write,workload
from summarize import source_data,run_info,select,compute_tail
from ledger import decompose,tier
from coverage import audit
def main():
    src,news=source_data();rows=[];ops=[];flags=[];budget_cost=[]
    for v in ['pp4k','owner1k','owner2k']:
        files=sorted((D/'runs_verified'/v).glob('*/success'))
        with ThreadPoolExecutor(4) as pool:rs=list(pool.map(lambda f:run_info(f.parent,src)[0],files))
        rows+=rs
        for t,l in sorted({(r['trace'],r['layout']) for r in rs}):
            rr=[r for r in rs if (r['trace'],r['layout'])==(t,l)]
            for label,a,b,w in select(rr):
                out=dict(campaign=v,trace=t,layout=l,point=label,c_lo=a['c'],c_hi=b['c'],weight_hi=w)
                out.update({k:float(a[k])*(1-w)+float(b[k])*w for k in ['req_s_gpu','ttft_mean_s','ttft_p90_s','busy_pct','capacity_busy_pct']})
                ops.append(out)
                pp_detail=[]
                for r in (a,b) if a is not b else (a,):
                    run=D/'runs_verified'/v/f"{t}_{l}_c{r['c']}"
                    import json
                    cache=run/'coverage.json'
                    if not cache.exists():cache.write_text(json.dumps(audit(run)))
                    flags.append(dict(campaign=v,trace=t,layout=l,c=r['c'],**json.loads(cache.read_text())))
                    if v=='pp4k':
                        cache=run/'pp-detail.json'
                        if not cache.exists() or 'tail_pct_req' not in json.loads(cache.read_text()):
                            x={**decompose(run),**tier(run)}
                            _,bins=workload(run,src)
                            tail=next((z for z in bins if z['declared_new']=='≥32k'),{})
                            x.update({k:float(tail.get(col,0.)) for k,col in [('tail_pct_req','pct_req'),('tail_pct_sum_ttft','pct_sum_ttft'),('tail_pct_processed','pct_processed')]})
                            x.update(zip(('tail_compute_pct','tail_compute_lower_pct','tail_compute_upper_pct'),compute_tail(run,t,news)[3:]))
                            cache.write_text(json.dumps(x))
                        pp_detail.append(json.loads(cache.read_text()))
                if pp_detail:
                    x,y=pp_detail[0],pp_detail[-1]
                    budget_cost.append(dict(campaign=v,trace=t,layout=l,point=label,c_lo=a['c'],c_hi=b['c'],weight_hi=w,
                        **{k:x[k]*(1-w)+y[k]*w for k in x}))
    write('pp4k_cost_and_tiers.csv',budget_cost);write('alternative_curves.csv',rows);write('alternative_points.csv',ops);write('alternative_coverage.csv',flags)
if __name__=='__main__':main()
