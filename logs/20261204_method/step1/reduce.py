"""Reduce first-token events in a half-open event-time window. The source join is checked pointwise."""
import csv,json,math
from pathlib import Path
from collections import Counter
import numpy as np
import pyarrow.csv as ac
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
LO,HI=3600000,10800000
W=(HI-LO)/1000
def write(name,rows):
    if rows:
        import os
        target=D/name; temporary=target.with_name(target.name+f'.{os.getpid()}.tmp')
        with temporary.open('w') as f:
            w=csv.DictWriter(f,lineterminator="\n",fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
        temporary.replace(target)
def sources():
    res={}
    for t in ['agentx','v31']:
        p=D.parent/'step0'/f'{t}.csv'
        a=ac.read_csv(p,convert_options=ac.ConvertOptions(include_columns=['input_len','prefix_len','output_len']))
        res[t]=tuple(a[k].to_numpy().astype('int64') for k in ('input_len','prefix_len','output_len'))
    return res
def workload(run,src):
    label,num=run.name.rsplit('_c',1)
    t,l=label.split('_',1);c=int(num)
    cols='request_id arrival_time_ms ttft_ms finish_decode_time_ms num_output_tokens completed prefill_processed declared_prefix_tokens prefix_cache_hit_tokens fresh_prompt_tokens'.split()
    a=pq.read_table(run/'raw/request_slo.parquet',columns=cols)
    a={k:a[k].to_numpy() for k in cols}
    ids=a['request_id']
    inp,own,outs=src[t]
    prompt=inp[ids]+own[ids]
    same=prompt==a['fresh_prompt_tokens']+a['declared_prefix_tokens']
    # Unfinished requests can have no resolved-prefill counts.
    assert np.all(same[a['completed']]),(t,l,c,np.mean(same))
    first=a['arrival_time_ms']+a['ttft_ms']
    pick=(first>=LO)&(first<HI)&a['completed']; n=pick.sum()
    unfinished=(~a['completed'])&(a['arrival_time_ms']<HI)
    overdue=unfinished & (a['arrival_time_ms']<HI-60000)
    rec=dict(trace=t,layout=l,c=c,n=int(n),req_s_gpu=n/W/8,physical_total_tok_s_gpu=(prompt[pick]+1).sum()/W/8,
        original_io_equivalent_tok_s_gpu=(prompt[pick]+outs[ids[pick]]).sum()/W/8,actual_prefill_tok_s_gpu=a['prefill_processed'][pick].sum()/W/8,
        ttft_mean_s='',ttft_p90_s='',per_user_tok_s='',half1_req_s_gpu=int((pick&(first<(LO+HI)/2)).sum())/(W/2)/8,
        half2_req_s_gpu=int((pick&(first>=(LO+HI)/2)).sum())/(W/2)/8,unfinished_at_end=int(unfinished.sum()),overdue_at_end=int(overdue.sum()),oldest_unfinished_s=(HI-a['arrival_time_ms'][unfinished].min())/1000 if unfinished.any() else 0)
    if n:
        assert np.all(a['num_output_tokens'][pick]==1)
        own_cut=own[ids[pick]]
        candidate=np.maximum(0,a['declared_prefix_tokens'][pick].astype('int64')-own_cut)
        realized=np.clip(a['prefix_cache_hit_tokens'][pick].astype('int64')-own_cut,0,candidate)
        rec.update(extra_cross_candidate_tok_per_req=float(candidate.mean()),
                   extra_cross_hit_tok_per_req=float(realized.mean()),
                   extra_cross_recovery_pct=float(100*realized.sum()/candidate.sum()) if candidate.sum() else 0.)

        rec.update(ttft_mean_s=a['ttft_ms'][pick].mean()/1000,ttft_p90_s=np.quantile(a['ttft_ms'][pick],.9)/1000)
    tail=[]
    for label,mask in [('0–2k',a['fresh_prompt_tokens']<2048),('2–8k',(a['fresh_prompt_tokens']>=2048)&(a['fresh_prompt_tokens']<8192)),('8–32k',(a['fresh_prompt_tokens']>=8192)&(a['fresh_prompt_tokens']<32768)),('≥32k',a['fresh_prompt_tokens']>=32768)]:
        k=pick&mask
        if n and k.any(): tail.append(dict(trace=t,layout=l,c=c,declared_new=label,requests=int(k.sum()),pct_req=100*k.sum()/n,pct_processed=100*a['prefill_processed'][k].sum()/a['prefill_processed'][pick].sum(),pct_sum_ttft=100*a['ttft_ms'][k].sum()/a['ttft_ms'][pick].sum(),mean_ttft_s=a['ttft_ms'][k].mean()/1000,p90_ttft_s=np.quantile(a['ttft_ms'][k],.9)/1000))
    return rec,tail
if __name__=='__main__':
    src=sources();rs=[];tails=[]
    for f in sorted((D/'runs/main').glob('*/success')):
        r,tail=workload(f.parent,src);rs.append(r);tails+=tail
    write('curves.csv',rs);write('tail.csv',tails)
