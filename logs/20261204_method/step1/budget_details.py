"""Windowed kernel costs, rank barriers, and first-admission delay for the budget experiment."""
from collections import Counter
import json
import numpy as np
import pyarrow.parquet as pq
from budget_metrics import cached
from coverage import audit
from ledger import decompose,matrix
from reduce import LO,HI

def barrier_costs(run,tokens):
    by=Counter()
    for p in (run/'raw/cost_log').glob('*.parquet'):
        sec=json.loads((run/'raw/cost_manifest'/(p.stem+'.json')).read_text())['sections'][0]
        nodes=sec['nodes']
        if not any('Max' in n or 'Parallel' in n for n in nodes):continue
        def visit(i,scale):
            op,v=next(iter(nodes[i].items()))
            if op=='Leaf':return lambda cells:cells[:,v],sec['slots'][v]['name']
            children=range(v['children']['start'],v['children']['end'])
            parallel=op in ('Max','Parallel')
            mult=v['n'] if op=='Scale' else 1
            children=[visit(j,scale*mult/(len(children) if parallel else 1)) for j in children]
            first=children[0][1];actions=[f for f,_ in children]
            if not parallel:return lambda m:sum(f(m) for f in actions)*mult,first
            assert v['overlap']==1.
            group=('attention' if '.attn.' in first else 'dense_mlp' if '.mlp.' in first else 'other')
            def calc(m):
                vals=[f(m) for f in actions]
                peak=np.maximum.reduce(vals)
                by[group]+=np.sum((peak-np.mean(vals,axis=0))*frac)*scale
                return peak
            return calc,first
        evaluate,_=visit(0,1)
        for b in pq.ParquetFile(p).iter_batches(batch_size=512,columns=['wall_start_ms','total_time_ms','slot_time_ms']):
            a,ms=b[0].to_numpy(),b[1].to_numpy();over=np.maximum(0,np.minimum(HI,a+ms)-np.maximum(LO,a))
            if not over.any():continue
            frac=np.divide(over,ms,out=np.zeros_like(over),where=ms>0)
            evaluate(matrix(b[2]))
    return {'rank_wait_'+k:float(by[k]*8000/tokens) for k in ('attention','dense_mlp','other')}

def queue_stats(run):
    raw=run/'raw'
    cols=['request_id','arrival_time_ms','ttft_ms','completed','fresh_prompt_tokens']
    req=pq.read_table(raw/'request_slo.parquet',columns=cols)
    rid,arr,ttft,done,new=[req[k].to_numpy() for k in cols]
    mask=done&(arr+ttft>=LO)&(arr+ttft<HI)
    files=list((raw/'prefix_cache_event').glob('*.parquet'))
    e=pq.read_table(files,columns=['request_id','time_ms'],filters=[('tier','=','hbm'),('operation','=','activate')])
    ids=e[0].to_numpy();at=e[1].to_numpy()
    first=np.full(max(ids.max(initial=0),rid.max(initial=0))+1,np.inf)
    np.minimum.at(first,ids,at)
    delay=first[rid]-arr
    admitted=mask&(delay>=-.1)&(delay<=ttft+.2)
    out={'admission_matched_pct':100*admitted.sum()/max(1,mask.sum())}
    for k,take in [('all',admitted),('short',admitted&(new<2048))]:
        if take.any():
            out[k+'_queue_p90_ms']=float(np.quantile(np.maximum(0,delay[take]),.9))
            out[k+'_after_admit_p90_ms']=float(np.quantile(np.maximum(0,ttft[take]-delay[take]),.9))
            out[k+'_ttft_p90_ms']=float(np.quantile(ttft[take],.9))
    p=sorted((raw/'cost_log').glob('*'))[0]
    v=pq.read_table(p,columns=['wall_start_ms','total_time_ms'])
    a,ms=v[0].to_numpy(),v[1].to_numpy()
    out['first_stage_iter_p90_ms']=float(np.quantile(ms[(a>=LO)&(a<HI)],.9))
    return out

def details(run):
    def calc(run):
        item=decompose(run);coverage=audit(run)
        waits=barrier_costs(run,item['executed_tokens'])
        assert abs(sum(waits.values())-item['rank_wait'])<max(.002,item['rank_wait']*.0001),(run,waits,item['rank_wait'])
        return {**item,**coverage,**waits,**queue_stats(run)}
    result=cached(run,'budget-detail-v2.json',calc)
    def per_layer(p):
        files=sorted((p/'raw/cost_log').glob('*.parquet'))
        if len(files)>1:
            assert result['rank_wait_attention']==result['rank_wait_dense_mlp']==0
            return dict(attention_wait_us_per_layer_step=0.,dense_wait_us_per_layer_step=0.)
        x=pq.read_table(files[0],columns=['wall_start_ms','total_time_ms'])
        start,ms=x[0].to_numpy(),x[1].to_numpy()
        ov=np.maximum(0.,np.minimum(HI,start+ms)-np.maximum(LO,start))
        steps=np.divide(ov,ms,out=np.zeros_like(ov),where=ms>0).sum(dtype=np.float64)
        factor=result['executed_tokens']/8/steps
        return dict(attention_wait_us_per_layer_step=result['rank_wait_attention']*factor/68,
                    dense_wait_us_per_layer_step=result['rank_wait_dense_mlp']*factor/4)
    return {**result,**cached(run,'per-layer-wait-v1.json',per_layer)}
