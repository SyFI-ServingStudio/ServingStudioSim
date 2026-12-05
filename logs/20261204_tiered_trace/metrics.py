"""Windowed M4 study metrics, with per-point independent counter checks."""
import csv
import json
import re
import sys
import yaml
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent/'20261204_full_trace'))
# Import the round-one implementation under an unambiguous module name.
import importlib.util
spec = importlib.util.spec_from_file_location('round_one', STUDY.parent/'20261204_full_trace/metrics.py')
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)
LO, HI = r1.LO, r1.HI
GPU = 8
SEC = (HI-LO)/1000
PCTS = (10,50,90,99)


def queue_metrics(raw):
    meta = json.loads((raw/'run_meta.json').read_text())
    names = meta['stage_vocab']['names']
    tab = pq.read_table(raw/'request_slo.parquet', columns=['stage_times_ms','stage_codes','arrival_time_ms','ttft_ms'])
    times = tab['stage_times_ms'].combine_chunks()
    codes = tab['stage_codes'].combine_chunks()
    offsets = times.offsets.to_numpy()
    assert np.array_equal(offsets,codes.offsets.to_numpy())
    ts = times.flatten().to_numpy()
    cs = codes.flatten().to_numpy()
    # Each pending stage lasts until the next transition, or the stop time.
    pending = np.flatnonzero(cs == names.index('pending:prefill'))
    last = np.isin(pending+1,offsets[1:])
    ends = np.full(len(pending),HI)
    ends[~last] = ts[pending[~last]+1]
    ticks = np.arange(LO,HI,60000.)+30000
    queue = np.searchsorted(np.sort(ts[pending]),ticks,'right')-np.searchsorted(np.sort(ends),ticks,'right')
    means = queue.reshape(4,-1).mean(axis=1)
    first = tab['arrival_time_ms'].to_numpy()+tab['ttft_ms'].to_numpy()
    selected = (first>=LO)&(first<HI)
    p50 = np.percentile(tab['ttft_ms'].to_numpy()[selected],50) if selected.any() else np.nan
    # A sustained rise must outlast ordinary workload bursts.
    growth = all(np.diff(means)>0) and np.percentile(queue[-30:],10)>np.percentile(queue[:30],90)
    arrivals=tab['arrival_time_ms'].to_numpy()
    in_window=(arrivals>=LO)&(arrivals<HI)
    open_pending=ts[pending[last]]
    return {**{f'queue_mean_q{i+1}':v for i,v in enumerate(means)},'queue_max':int(queue.max()),
            'queue_end':len(open_pending),
            'oldest_end_queue_s':(HI-open_pending.min())/1000 if len(open_pending) else 0.,
            'arrivals_in_window':int(in_window.sum()),
            'window_arrivals_without_first_at_end':int(np.sum(in_window & ~np.isfinite(first))),
            'ttft_gate_s':p50/1000,'stop_reason':('TTFT p50 > 30 s' if p50>30000 else
            'queue growing' if growth else 'no first tokens' if not selected.any() else '')}


def tier_metrics(raw,req,selected):
    pools = json.loads((raw/'kv_cache.json').read_text())['pools']
    # Service time excludes earlier reads on the same serialized channel.
    # The persisted loaded_tokens counter verifies the reconstruction independently.
    events = pq.read_table(next((raw/'prefix_cache_event').glob('*.parquet')),
        columns=['reason','request_id','partition_id','time_ms','ready_ms','hit_tokens','tier','sequence','cache_used_units_after'])
    ev = events.filter(pc.equal(events['reason'],'read')).sort_by([('sequence','ascending')]).to_pydict()
    physical = Counter()
    by_req = {}
    rereads = Counter()
    counters = Counter()
    channels = {}
    by_pool = {p['group_id']:p for p in pools}
    for i,rid in enumerate(ev['request_id']):
        part, tier = ev['partition_id'][i], ev['tier'][i]
        key = (part,tier)
        p = by_pool[part]
        t = p['tiers']
        bpt = t['bytes']['per_token']
        assert bpt == 18564 and t['bytes']['state']==0
        rate = next(s['read_gb_per_s'] for s in t['tiers'] if s['tier']==tier)*1.e9
        end = ev['ready_ms'][i]
        start = max(ev['time_ms'][i], channels.get(key,0.))
        channels[key] = end
        loaded = round((end-start)*rate/1000/bpt)
        assert 0 <= loaded <= ev['hit_tokens'][i]
        counters[key]+=loaded
        physical[tier] += p['attention_shards']*rate/1000*max(0.,min(HI,end)-max(LO,start))
        # Pressure can evict a restored copy before admission. Bill every read
        # on its channel, but assign the usable hit only to the last read.
        if rid in by_req:
            rereads[part]+=1
        by_req[rid] = (tier,ev['hit_tokens'][i],loaded)
    for p in pools:
        assert rereads[p['group_id']]==p.get('tiers',{}).get('rereads',0)
        for t in p.get('tiers',{}).get('tiers',[]):
            assert counters[p['group_id'],t['tier']]==t['loaded_tokens'], (raw,t,counters)
    hit = int(np.nansum(req['prefix_cache_hit_tokens'][selected],dtype=np.float64))
    total = int((req['fresh_prompt_tokens'][selected]+req['declared_prefix_tokens'][selected]).sum(dtype=np.uint64))
    credit = Counter()
    for rid,h in zip(req['request_id'][selected],req['prefix_cache_hit_tokens'][selected]):
        if rid in by_req:
            tier,returned,loaded=by_req[rid]
            # Admission can recompute the last token even on a complete prompt hit.
            # The loaded suffix starts after the prefix already in HBM.
            credit[tier]+=max(0,min(int(h),returned)-(returned-loaded))
    credit['hbm'] = hit-sum(credit.values())
    peak = {}
    for tier in ('dram','ssd'):
        vals = events['cache_used_units_after'].filter(pc.equal(events['tier'],tier))
        peak[tier+'_peak_GB_gpu'] = (pc.max(vals).as_py() or 0)*18564/1e9
    credit['miss'] = total-hit
    reusable = int(req['declared_prefix_tokens'][selected].sum(dtype=np.uint64))
    assert min(credit.values())>=0 and sum(credit.values())==total and total>0
    return {'tier_rereads_full_run':sum(rereads.values()),**peak,**{f'{k}_prompt_pct':100*credit[k]/total for k in ('hbm','dram','ssd','miss')},
            **{f'{k}_declared_pct':100*(credit[k] if k!='miss' else reusable-hit)/reusable for k in ('hbm','dram','ssd','miss')},
            **{f'{k}_read_Bps_node':physical[k]/SEC for k in ('dram','ssd')},
            **{f'{k}_read_Bps_gpu':physical[k]/SEC/GPU for k in ('dram','ssd')}}


def token_intervals(raw):
    # Flatten in chunks. Remove request boundaries before computing pooled ITL.
    pieces = []
    count = 0
    for batch in pq.ParquetFile(raw/'request_slo.parquet').iter_batches(columns=['output_token_times'],batch_size=1024):
        arr = batch.column(0)
        ts = arr.flatten().to_numpy()
        if len(ts)==0:
            continue
        count+=np.count_nonzero((ts>=LO)&(ts<HI))
        mask = (ts[1:]>=LO)&(ts[1:]<HI)
        cuts = arr.offsets.to_numpy()-arr.offsets[0].as_py()
        mask[cuts[(cuts>0)&(cuts<len(ts))]-1]=False
        pieces.append(np.diff(ts)[mask])
    intervals=np.concatenate(pieces)
    p90 = np.percentile(intervals,90)
    assert p90>0
    return dict(itl_p90_ms=p90,interactivity_tps=1000/p90,token_intervals=len(intervals),
                output_exact_tps=count/SEC/GPU,zero_itl_pct=100*np.mean(intervals==0))


def iteration_metrics(raw):
    histogram=Counter()
    pf_work=0
    pref_only=0
    manifest=json.loads(next((raw/'cost_manifest').glob('*.json')).read_text())
    sec,=[s for s in manifest['sections'] if s['section']=='iter']
    plan=r1.cost_plan(sec)
    cols=['wall_start_ms','groups','total_time_ms','slot_time_ms','slot_coverage']
    shares={phase:np.zeros(len(r1.COLUMNS)) for phase in ('all','decode_only')}
    durations=Counter()
    counts=Counter()
    error=0.
    extra_iters=uncovered_iters=0
    for batch in pq.ParquetFile(next((raw/'cost_log').glob('*.parquet'))).iter_batches(columns=cols,batch_size=2048):
        ts=batch.column(0).to_numpy()
        sel=(ts>=LO)&(ts<HI)
        if not sel.any():
            continue
        groups=batch.column(1)
        offsets=groups.offsets.to_numpy()-groups.offsets[0].as_py()
        values=groups.flatten()
        def aggregate(field):
            return np.diff(np.r_[0,np.cumsum(values.field(field).to_numpy(),dtype=np.int64)][offsets])[sel]
        decode=aggregate('decode_request_count')
        pf=aggregate('prefill_tokens')
        pf_work+=pf.sum()
        pref_only+=np.count_nonzero(decode==0)
        vals,n=np.unique(decode[decode>0],return_counts=True)
        histogram.update(dict(zip(map(int,vals),map(int,n))))
        slots=batch.column(3).flatten().to_numpy().reshape(len(ts),-1)[sel]
        flags=batch.column(4).flatten().to_numpy().reshape(len(ts),-1)[sel]
        extra_iters+=np.count_nonzero(np.any((flags&1)!=0,axis=1))
        uncovered_iters+=np.count_nonzero(np.any((flags&4)!=0,axis=1))
        folded=r1.fold(plan,slots)
        logged=batch.column(2).to_numpy()[sel].astype(float)
        np.testing.assert_allclose(folded.sum(axis=1),logged,atol=.005,rtol=1e-5)
        error=max(error,float(np.abs(folded.sum(axis=1)-logged).max()))
        for phase,mask in [('all',np.full(len(pf),True)),('decode_only',(decode>0)&(pf==0))]:
            shares[phase]+=folded[mask].sum(axis=0)
            durations[phase]+=logged[mask].sum()
            counts[phase]+=mask.sum()
    assert histogram
    data=np.repeat(list(histogram),list(histogram.values()))
    row=dict(decode_iters=len(data),prefill_only_iters=pref_only,decode_batch_mean=data.mean(),
             **{f'decode_batch_p{q}':np.percentile(data,q,method='inverted_cdf') for q in PCTS},
             decode_batch_max=data.max(),prefill_scheduled_tps=pf_work/SEC/GPU,
             max_reconcile_error_ms=error,iterations=counts['all'],decode_only_iters=counts['decode_only'],
             extrapolated_iters=extra_iters,uncovered_iters=uncovered_iters)
    for phase,pre in [('all',''),('decode_only','decode_only_')]:
        den=durations[phase]
        row[pre+'mean_iter_ms']=den/counts[phase] if counts[phase] else np.nan
        for col,val in zip(r1.COLUMNS,shares[phase]):
            row[pre+col+'_pct']=100*val/den if den else np.nan
    return row,histogram


def compute(run):
    raw=run/'raw'
    summary=json.loads((run/'summary.json').read_text())
    assert (summary['cause'],summary['sim_ms'],summary['num_gpus'])==('DurationReached',HI,GPU)
    layout,mode,conc=re.fullmatch(r'(tp8|dp8|owner_g[48])_(tier|control|d\d+_s\d+)_c(\d+)',run.name).groups()
    cfg=yaml.safe_load((raw/'run_config.yaml').read_text())
    group=cfg['pools']['main']['groups'][0]
    worker=group['worker']
    dram=int(worker.get('dram_tier_gb',0))
    ssd=int(worker.get('ssd_tier_gb',0)*GPU/1000)
    identity=dict(trace=run.parent.name,layout=layout,concurrency=int(conc),dram_GB_gpu=dram,ssd_TB_node=ssd)
    assert group['gpu']=='NVIDIA B200' and worker['draft_tokens']==8 and worker['acceptance_seed']==73
    assert cfg['workload']['max_concurrency']==int(conc)
    assert cfg['io']['log_output_token_times'] and cfg['io']['cost_log_mode']=='full'
    assert all((p.get('tiers') is not None)==bool(dram or ssd)
               for p in json.loads((raw/'kv_cache.json').read_text())['pools'])
    row={**identity,'sessions_per_gpu':int(conc)/GPU}
    req=r1.read_columns(raw/'request_slo.parquet',['request_id','arrival_time_ms','finish_decode_time_ms','ttft_ms',
            'tpot_mean_ms','num_output_tokens','declared_prefix_tokens','fresh_prompt_tokens','prefix_cache_hit_tokens'])
    state=r1.read_columns(raw/'request_state.parquet',['logging_time','decode_tokens_cum','prefill_tokens_cum'])
    row.update(r1.window_metrics(LO,HI,req,state))
    row.update(token_intervals(raw))
    row["inverse_p90_request_tpot_tps"]=1000/row["tpot_p90_ms"]
    row['prefill_processed_tps']=np.diff(np.interp([LO,HI],state['logging_time'],state['prefill_tokens_cum']))[0]/SEC/GPU
    row['round1_method_output_tps']=row['output_tps']
    row['output_tps']=row['output_exact_tps']
    row['total_processed_tps']=row['output_tps']+row['prefill_processed_tps']
    row['total_exact_tps']=row['output_exact_tps']+row['prefill_processed_tps']
    first=req['arrival_time_ms']+req['ttft_ms']
    selected=(first>=LO)&(first<HI)
    row['logical_input_tps']=(req['declared_prefix_tokens'][selected]+req['fresh_prompt_tokens'][selected]).sum()/SEC/GPU
    row['total_logical_tps']=row['logical_input_tps']+row['output_tps']
    row.update(tier_metrics(raw,req,selected))
    row.update(queue_metrics(raw))
    stats,hist=iteration_metrics(raw)
    row.update(stats)
    assert row['iterations']==row['decode_iters']+row['prefill_only_iters']
    capacity=json.loads((raw/'kv_cache.json').read_text())['pools'][0]['result']['capacity_tokens']
    target=r1.read_columns(raw/'request_slo.parquet',['target_output_tokens'])['target_output_tokens']
    longest=req['declared_prefix_tokens']+req['fresh_prompt_tokens']+target
    row.update(hbm_GB_gpu=worker['attn_gpu_memory_gb'],max_trace_context=int(longest.max()),
               max_pool_tokens=capacity,requests_over_pool_capacity=int(np.sum(longest>capacity)),
               run_dir=str(run.resolve().relative_to(STUDY)))
    return row,[{**identity,'decode_requests':n,'iterations':v,'fraction':v/row['decode_iters']} for n,v in sorted(hist.items())]


def writecsv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    runs=sorted(p.parent for p in (STUDY/'runs').glob('*/*/summary.json'))
    with ProcessPoolExecutor(max_workers=6) as executor:
        cases=list(executor.map(compute,runs))
    writecsv(STUDY/'metrics.csv',[r for r,_ in cases])
    writecsv(STUDY/'decode_batch.csv',[item for _,h in cases for item in h])
