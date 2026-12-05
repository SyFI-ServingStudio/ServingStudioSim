"""Step-1 production worker, original session-aware traces, target-only EP groups."""
import csv,json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import yaml
from prepare import D,R,S,weights,TPL,routed
from runpool import run_one

P=S.parent/'step1'
family='corrected_prefill' if '--corrected' in sys.argv else 'prefill'
def task(trace,l,ep,c,family=family):
    cfg=yaml.safe_load((P/'presets_verified'/f'production_{trace}_{l}_c128.yaml').read_text())
    g=cfg['pools']['main']['groups'][0]
    tp=TPL[l]
    routed(g['arch'])['dp_size']=ep//tp
    g['worker']['attn_gpu_memory_gb']=259.2-16-weights(tp,ep)[0]/1e9
    cfg['workload']['max_concurrency']=c
    run=D/family/trace/f'{l}_ep{ep}_full_k0_c{c}'
    cfg['io'].update(log_dir=str(run),cost_log_mode='stride',cost_log_stride_iterations=71)
    p=D/('presets_'+family)/trace/(run.name+'.yaml')
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    return run,p

def reduce(run):
    cached=run/'prefill_metrics.json'
    if cached.exists():return json.loads(cached.read_text())
    import re
    l,ep,c=re.fullmatch(r'(.+)_ep(\d+)_full_k0_c(\d+)',run.name).groups();ep=int(ep)
    a=pq.read_table(run/'raw/request_slo.parquet',columns=['arrival_time_ms','ttft_ms','completed','num_output_tokens','prefill_processed','fresh_prompt_tokens','declared_prefix_tokens'])
    a={k:a[k].to_numpy() for k in a.column_names}
    lo,hi=3600000,10800000
    ts=a['arrival_time_ms']+a['ttft_ms']
    pick=(ts>=lo)&(ts<hi)&a['completed'];n=int(pick.sum())
    assert n and np.all(a['num_output_tokens'][pick]==1)
    ttft=a['ttft_ms'][pick]/1000
    hourly=[int((pick&(ts>=a0)&(ts<a0+3600000)).sum())/3600/ep for a0 in (lo,lo+3600000)]
    result=dict(trace=run.parent.name,layout=l,ep=ep,c=int(c),status='ESTIMATED',n=n,
        ttft_mean_s=float(ttft.mean(dtype=float)),ttft_p90_s=float(np.quantile(ttft,.9)),req_s_gpu=n/7200/ep,
        processed_tok_s_gpu=float(a['prefill_processed'][pick].sum()/7200/ep),
        logical_tok_s_gpu=float((a['fresh_prompt_tokens'][pick]+a['declared_prefix_tokens'][pick]+1).sum()/7200/ep),
        hour2_req_s_gpu=hourly[0],hour3_req_s_gpu=hourly[1],oldest_unfinished_s=float(max((hi-a['arrival_time_ms'][~a['completed']])/1000,default=0)))
    cached.write_text(json.dumps(result)+'\n')
    return result
if __name__=='__main__':
    if 'reduce' not in sys.argv:
        tasks=[]
        for ep in (16,32):
            for tr in ('agentx','v31'):
                for layout in ('owner_g8','owner_g4','dp8'):
                    # Normalize by the EP group size, including loads on either side of 1 s.
                    loads=([2,8,12,16,24,40,80] if tr=='agentx' else [4,12,24,36,48,80,120])
                    for n in loads:tasks.append(task(tr,layout,ep,ep*n))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run_one,sorted(tasks,key=lambda t:-int(t[0].name.rsplit('_c',1)[1]))))
    rows=[reduce(p.parent) for p in sorted((D/family).glob('*/*/success'))]
    if rows:
        from summarize import write
        write('prefill.csv' if family=='corrected_prefill' else 'before_prefill.csv',rows)
