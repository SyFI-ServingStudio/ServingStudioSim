from concurrent.futures import ThreadPoolExecutor
import csv,json, math,os
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.csv as ac
import pyarrow.parquet as pq
from reduce import D,LO,HI,W,workload,write
from ledger import times_and_tokens,decompose,tier,GROUPS,pipeline_activity,active_kv_write
def source_data():
    full={}; new={}
    for t in ['agentx','v31']:
        use=['prefix_len','input_len','output_len']+(['prefix_from_len'] if t=='agentx' else [])
        x=ac.read_csv(D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv'),convert_options=ac.ConvertOptions(include_columns=use))
        p,n,o=(x[k].to_numpy().astype('int64') for k in use[:3]);full[t]=(n,p,o)
        new[t]=n-(np.maximum(p,np.nan_to_num(x['prefix_from_len'].to_numpy()))-p) if t=='agentx' else n
    return full,new
def run_info(run,src):
    r,ta=workload(run,src)
    a=times_and_tokens(run)
    r['busy_pct']=a[:,1].sum()/(W*10)
    r['capacity_busy_pct']=pipeline_activity(run)[1]/(W*10) if '_pp' in run.name else r['busy_pct']
    r['half_drift_pct']=100*(r['half2_req_s_gpu']-r['half1_req_s_gpu'])/r['req_s_gpu'] if r['n'] else ''
    r['campaign']=run.parent.name
    return r,ta
def select(rows):
    rows=sorted(rows,key=lambda r:r['c'])
    # Evaluate the first upward crossing on the low-load branch.
    pair=next(((a,b) for a,b in zip(rows,rows[1:]) if a['n'] and b['n'] and a['ttft_mean_s']<=1<=b['ttft_mean_s']),None)
    res=[]
    if pair:
        a,b=pair;w=(1-a['ttft_mean_s'])/(b['ttft_mean_s']-a['ttft_mean_s'])
        res.append(('TTFT 1 s',a,b,w))
    eligible=[r for r in rows if r['n'] and abs(r['half_drift_pct'])<=25 and float(r['capacity_busy_pct'])>=94 and r['oldest_unfinished_s']<600]
    if eligible:
        peak=max(r['req_s_gpu'] for r in eligible)
        winner=next(r for r in eligible if r['req_s_gpu']>=.98*peak)
        res.append(('saturation',winner,winner,0.))
    else:
        candidates=[r for r in rows if r['n'] and abs(r['half_drift_pct'])<=25 and r['oldest_unfinished_s']<600] or [r for r in rows if r['n']]
        if candidates:
            winner=max(candidates,key=lambda r:r['req_s_gpu'])
            res.append(('observed peak',winner,winner,0.))
    return res
def compute_tail(run,trace,news):
    a=times_and_tokens(run,True)
    chunks=ac.read_csv(run/'chunks.csv',read_options=ac.ReadOptions(column_names=['it','id','rows']))
    it,ids,rows=[chunks[k].to_numpy() for k in ['it','id','rows']]
    k=np.digitize(news[trace][ids],[2048,8192,32768])
    iters=a[:,0].astype(int);n=it.max()+1
    cnt=np.stack([np.bincount(it,weights=rows*(k==klass),minlength=n)[iters] for klass in range(4)],axis=1)
    tot=cnt.sum(axis=1)
    assert np.all(tot>0)
    if '_pp' in run.name:
        assert np.all(tot>=a[:,2]-.01) and (tot-a[:,2]).sum()/tot.sum()<.005
    else:assert np.allclose(tot[1:-1],a[1:-1,2])
    active=a[:,3:].sum(axis=1)
    return [(active*(cnt[:,i]/tot)).sum()/active.sum()*100 for i in range(4)]+[(active*(cnt[:,3]==tot)).sum()/active.sum()*100,(active*(cnt[:,3]>0)).sum()/active.sum()*100]
def summarize():
    src,news=source_data(); rows=[];tails=[];control=[]
    for name in ['production','fifo','short','fair_long','noshare','budget4k','fifo_budget','hbm','dram32','dram150','risk_first','queue_io','fifo_strict','cp_parallel_tiers']:
        files=sorted((D/'runs_verified'/name).glob('*/success'))
        with ThreadPoolExecutor(4) as pool:
            for r,ta in pool.map(lambda f:run_info(f.parent,src),files):
                (rows if name=='production' else control).append(r)
                if name=='production':tails+=ta
    write('curves.csv',rows);write('tail.csv',tails);write('scheduling.csv',control)
    cache_controls=[]
    for r in control:
        if r['campaign'] not in ('hbm','dram32','dram150'):continue
        t,l,c=r['trace'],r['layout'],r['c']
        for v in ([r['campaign'],'production'] if r['campaign']=='hbm' else [r['campaign']]):
            run=D/'runs_verified'/v/f'{t}_{l}_c{c}'
            if not (run/'success').exists():continue
            stats=tier(run)
            cv=r if v==r['campaign'] else next(x for x in rows if (x['trace'],x['layout'],x['c'])==(t,l,c))
            cache_controls.append(dict(trace=t,layout=l,c=c,campaign=v,req_s_gpu=cv['req_s_gpu'],ttft_mean_s=cv['ttft_mean_s'],**stats))
    write('cache_controls.csv',cache_controls)
    groups=defaultdict(list)
    for r in rows:groups[r['trace'],r['layout']].append(r)
    det=[];operating=[]; tailpoints=[]
    for (t,l),rr in groups.items():
        for label,a,b,w in select(rr):
            base=dict(trace=t,layout=l,point=label,c_lo=a['c'],c_hi=b['c'],weight_hi=w)
            interp=lambda k:float(a[k])*(1-w)+float(b[k])*w
            operating.append(dict(**base,per_user_tok_s="",tpot_p90_ms="",**{k:interp(k) for k in ['req_s_gpu','physical_total_tok_s_gpu','original_io_equivalent_tok_s_gpu','ttft_mean_s','ttft_p90_s','busy_pct','half_drift_pct','oldest_unfinished_s','extra_cross_candidate_tok_per_req','extra_cross_hit_tok_per_req','extra_cross_recovery_pct']}))
            combo=[]
            for r in [a,b]:
                run=D/'runs_verified/production'/f"{t}_{l}_c{r['c']}"
                cache=run/'detail.json'
                if not cache.exists() or 'hbm_dma_write_GBps_gpu' not in json.loads(cache.read_text()):
                    x={**decompose(run),**tier(run)}
                    ts=compute_tail(run,t,news)
                    x.update(zip(['short_compute_pct','medium_compute_pct','large_compute_pct','tail_compute_pct','tail_compute_lower_pct','tail_compute_upper_pct'],ts))
                    cache.write_text(json.dumps(x))
                detail=json.loads(cache.read_text())
                if 'executed_kv_write_GBps_gpu' not in detail:
                    detail['executed_kv_write_GBps_gpu']=active_kv_write(run,detail['executed_tokens'])
                    cache.write_text(json.dumps(detail))
                combo.append(detail)
            d=dict(**base,**{k:combo[0][k]*(1-w)+combo[1][k]*w for k in combo[0]})
            for metric in ('pct_req','pct_sum_ttft','pct_processed'):
                def tail_stat(c):
                    return next((r[metric] for r in tails if (r['trace'],r['layout'],r['c'],r['declared_new'])==(t,l,c,'≥32k')),0.)
                d['tail_'+metric]=tail_stat(a['c'])*(1-w)+tail_stat(b['c'])*w
            d.setdefault('stage_bubble',0.);d.setdefault('pipe_transfer_only',0.);d.setdefault('pipe_send_GBps_gpu',0.)
            det.append(d)
    write('operating_points.csv',operating);write('decomposition_and_tiers.csv',det)
if __name__=='__main__':summarize()
