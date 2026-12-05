"""Reduce an hour-1 to hour-3 window and sampled cost-tree leaves from each raw run."""
import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import yaml

D=Path(__file__).resolve().parent
import importlib.util
_spec=importlib.util.spec_from_file_location('m4_full_trace_metrics',D.parent/'20261204_full_trace/metrics.py')
fold=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fold)
LO,HI=3600000.,10800000.
DEN=8*(HI-LO)/1000.
GROUPS=('moe','dense_gemm','attention','indexer','draft','comm','other')
def category(s):
    name,kind=s['name'],s['kind']
    if '.draft.' in name or '.aux_gather.' in name: return 'draft'
    if '.moe_layers.moe.' in name: return 'moe'
    if '.indexer.' in name: return 'indexer'
    if kind=='sparse_shared_kv_mqa_attention': return 'attention'
    if 'gemm' in kind: return 'dense_gemm'
    if 'all_reduce' in kind or 'all_gather' in kind or 'reduce_scatter' in kind or 'batch_sharded_' in name and 'sample' not in name: return 'comm'
    return 'other'
fold.COLUMNS=GROUPS
fold.category=category

def costs(raw):
    sec,=[s for s in json.loads(next((raw/'cost_manifest').glob('*.json')).read_text())['sections'] if s['section']=='iter']
    plan=fold.cost_plan(sec)
    buckets={}
    total=extrap=uncovered=0
    err=0.
    logs=list((raw/'cost_log').glob('*.parquet'))
    if not logs:
        summary=json.loads((raw.parent/'summary.json').read_text())
        assert summary['requests_finished'] < 71 and summary['decode_tokens'] < 71*9,raw
        return [],dict(decode_step_samples=0,samples_extrapolated=0,samples_uncovered=0,max_cost_tree_error_ms=0.)
    for b in pq.ParquetFile(logs[0]).iter_batches(columns=['wall_start_ms','total_time_ms','groups','slot_time_ms','slot_coverage'],batch_size=512):
        ticks=b.column(0).to_numpy()
        groups=b.column(2)
        off=groups.offsets.to_numpy()-groups.offsets[0].as_py()
        def sums(field):
            return np.diff(np.r_[0,np.cumsum(groups.flatten().field(field).to_numpy(),dtype=np.int64)][off])
        bs=sums('decode_request_count')
        mask=(ticks>=LO)&(ticks<HI)&(sums('prefill_tokens')==0)&(bs>0)
        if not mask.any():continue
        bs=bs[mask]
        dt=b.column(1).to_numpy()[mask]
        arr=b.column(3).flatten().to_numpy().reshape(len(ticks),-1)[mask]
        flags=b.column(4).flatten().to_numpy().reshape(len(ticks),-1)[mask]
        extrap+=np.any(flags&1,axis=1).sum();uncovered+=np.any(flags&4,axis=1).sum()
        parts=fold.fold(plan,arr)
        np.testing.assert_allclose(parts.sum(axis=1),dt,rtol=1e-5,atol=.005)
        err=max(err,np.abs(parts.sum(axis=1)-dt).max())
        total+=len(dt)
        for n in np.unique(bs):
            sel=bs==n
            key=int(n)
            buckets.setdefault(key,np.zeros(2+len(GROUPS)))
            buckets[key]+=np.r_[sel.sum(),dt[sel].sum(dtype=float),parts[sel].sum(axis=0)]
    rows=[]
    for key,(count,time,*parts) in sorted(buckets.items()):
        rows.append(dict(batch=key,samples=int(count),step_ms=time/count,**{k+'_ms':v/count for k,v in zip(GROUPS,parts)},prefix_read_ms=0.))
    return rows,dict(decode_step_samples=total,samples_extrapolated=int(extrap),samples_uncovered=int(uncovered),max_cost_tree_error_ms=err)

def window(x):return (x>=LO)&(x<HI)
def score(run):
    trace=run.parent.name
    layout,ep,cohort,k,c=re.fullmatch(r'(tp8|dp8|owner_g[48])_ep(8|16|32|64)_(full|fit)_k(0|8)_c(\d+)',run.name).groups()
    ep=int(ep)
    DEN=ep*(HI-LO)/1000.
    raw=run/'raw'
    info=json.loads((run/'summary.json').read_text())
    assert info['cause']=='DurationReached' and info['sim_ms']==HI and info['num_gpus']==ep
    cfg=yaml.safe_load((raw/'run_config.yaml').read_text())
    assert cfg['workload']['max_concurrency']==int(c) and cfg['pools']['main']['groups'][0]['arch']['routing']=='popularity'
    ident=dict(trace=trace,cohort=cohort,layout=layout,ep=ep,k=int(k),concurrency=int(c),status='ESTIMATED' if ep>8 else 'EP8_SIM')
    req=fold.read_columns(raw/'request_slo.parquet',['arrival_time_ms','finish_decode_time_ms','ttft_ms','tpot_mean_ms','declared_prefix_tokens','fresh_prompt_tokens','num_output_tokens','target_output_tokens','completed','prefill_processed'])
    start=req['arrival_time_ms']+req['ttft_ms']
    finished=window(req['finish_decode_time_ms']) & req['completed']
    first=window(start)
    out=0
    for b in pq.ParquetFile(raw/'request_slo.parquet').iter_batches(columns=['output_token_times'],batch_size=256):
        out+=window(b.column(0).flatten().to_numpy()).sum()
    state=fold.read_columns(raw/'request_state.parquet',['logging_time','decode_tokens_cum'])
    delta=np.diff(np.interp([LO,HI],state['logging_time'],state['decode_tokens_cum']))[0]
    mid=(LO+HI)/2
    hourly=[int((finished & ((req['finish_decode_time_ms']<mid) if j==0 else (req['finish_decode_time_ms']>=mid))).sum())/(DEN/2) for j in (0,1)]
    unfinished=~req['completed']
    oldest=(HI-req['arrival_time_ms'][unfinished].min())/1000 if unfinished.any() else 0.
    inp=req['declared_prefix_tokens']+req['fresh_prompt_tokens']
    metrics={}
    for label,mask in [('finish',finished),('first',first)]:
        tpot=req['tpot_mean_ms'][mask&(req['num_output_tokens']>1)&np.isfinite(req['tpot_mean_ms'])]
        ttft=req['ttft_ms'][mask]
        def quant(a,q):return float(np.percentile(a,q)) if len(a) else None
        metrics.update({label+'_n':int(mask.sum()), label+'_input_tokens':int(inp[mask].sum()),label+'_output_tokens':int(req['num_output_tokens'][mask].sum()),
            label+'_tpot_n':len(tpot),label+'_tpot_p90_ms':quant(tpot,90),label+'_ttft_avg_ms':float(ttft.mean(dtype=float)) if len(ttft) else None,label+'_ttft_p90_ms':quant(ttft,90)})
    assert (req['fresh_prompt_tokens']==1).all()
    assert np.all(req['prefill_processed'][np.isfinite(req['prefill_processed'])]<=1)
    tiers=[t for p in json.loads((raw/'kv_cache.json').read_text())['pools'] for t in p['tiers']['tiers']]
    assert not any(t['loaded_tokens'] or t['written_tokens'] for t in tiers)
    splits,audit=costs(raw)
    for r in splits:r.update(ident)
    return {**ident,**metrics,'exact_window_output_tokens':int(out),'counter_output_tokens':round(delta,2),'total_finished':info['requests_finished'],'req_s_gpu_h2':hourly[0],'req_s_gpu_h3':hourly[1],'unfinished_at_end':int(unfinished.sum()),'oldest_unfinished_s':oldest,
        'pending_at_end':int((~np.isfinite(start)).sum()),'out_tok_s_gpu':out/DEN,'dram_read_bytes':0,'ssd_read_bytes':0,**audit},splits

def save(name,rows):
    with (D/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)


def reduce_one(run):
    r,splits=score(run)
    den=r['ep']*(HI-LO)/1000.
    n=r['finish_n'];t=r['finish_tpot_p90_ms']
    total=r['finish_input_tokens']+r['finish_output_tokens']
    r.update(req_s_gpu=n/den,logical_tok_s_gpu=total/den,user_tok_s=1000/t if t else None,
        ttft_avg_ms=r['first_ttft_avg_ms'],ttft_p90_ms=r['first_ttft_p90_ms'],
        gpu_ms_output=1000/r['out_tok_s_gpu'] if r['out_tok_s_gpu'] else None,
        usd_1k_req=(4000/3600)/(n/den) if n else None)
    num=sum(s['samples'] for s in splits)
    for key in ('step_ms','batch',*(g+'_ms' for g in GROUPS)):
        r['avg_'+key]=sum(s['samples']*s[key] for s in splits)/num if num else None
    log=(run/'stdout.log').read_text()
    peak=re.findall(r'^projection_group_peak=(\d+)$',log,re.M)
    r['peak_projection_group_requests']=max(map(int,peak),default=None)
    sys.path.insert(0,str(D))
    from prepare import TPL, WINDOW_BYTES, weights
    tp=TPL[r['layout']]
    wt,wd=weights(tp,r['ep'])
    gb=yaml.safe_load((run/'raw/run_config.yaml').read_text())['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb']
    # EP8 benchmarks retain the original preset's rounded budget and 64-slot node pool.
    slots=64 if r['ep']==8 else round((259.2-16-(wt+wd)/1e9-gb)*1e9*tp/WINDOW_BYTES)
    r['target_KV_GB']=gb
    r['draft_slots_per_group']=slots
    r['draft_fits']=r['k']==0 or (r['peak_projection_group_requests'] or r['concurrency'])<=slots
    # A depleted finite source cannot sustain the configured closed-loop cap.
    r['supply_ok']=r['unfinished_at_end']==r['concurrency']
    (run/'metrics.json').write_text(json.dumps(r)+'\n')
    with (run/'batch.csv').open('w') as f:
        if splits:
            w=csv.DictWriter(f,fieldnames=splits[0]);w.writeheader();w.writerows(splits)
    return str(run)
if __name__=='__main__':
    family=sys.argv[1] if len(sys.argv)>1 else 'runs'
    runs=[p.parent for p in sorted((D/family).glob('*/*/success')) if not (p.parent/'metrics.json').exists()]
    with ProcessPoolExecutor(6) as pool:
        for result in pool.map(reduce_one,runs): print(result,flush=True)
