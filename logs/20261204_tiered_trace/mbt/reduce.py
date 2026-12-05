"""Publish matched budget results and their exact step-level diagnostics."""
from concurrent.futures import ProcessPoolExecutor
import csv
from collections import defaultdict
from pathlib import Path
import sys
import json
import numpy as np
import yaml
from diagnostics import diagnostics,utilization,STUDY
from schedule import BASE,LOADS,LAYOUT,budgets,path,choose,keys
from metrics import compute,writecsv,r1,LO,HI
from method_metrics import completion_metrics
from publish_tables import read_rows,passing

CACHE=BASE/'.diagnostics'
CACHE.mkdir(exist_ok=True)
def step_stats(run):
    import hashlib
    stamp=str((run/'.complete').stat().st_mtime_ns)
    key=hashlib.sha256((str(run)+stamp+(BASE/'diagnostics.py').read_text()).encode()).hexdigest()
    out=CACHE/(key+'.json')
    if not out.exists():
        vals=diagnostics(run/'raw')
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(vals,default=lambda v:v.item()))
        tmp.replace(out)
    return json.loads(out.read_text())

def enrich_tier(row):
    run=STUDY/row['run_dir']
    return {**row,**step_stats(run),**utilization(row)}

def tiers():
    with ProcessPoolExecutor(max_workers=8) as ex:
        output=list(ex.map(enrich_tier,read_rows()))
    writecsv(STUDY/'metrics.csv',output)
    print('Enriched tier points:',len(output),flush=True)

def measured(case):
    run=STUDY/case['run_dir']; raw=run/'raw'
    stamp=f"{(run/'.complete').stat().st_mtime_ns}"
    cache=BASE/'.measurements'/run.relative_to(STUDY)/f'{stamp}.json'
    cache.parent.mkdir(exist_ok=True,parents=True)
    if not cache.exists():
        row,hist=compute(run)
        occupancy=r1.kv_occupancy(raw,LO,HI)
        row.update(hbm_used_pct=occupancy['kv_pct'],hbm_retained_pct=occupancy['retained_pct'],
                   hbm_in_use_pct=occupancy['kv_pct']-occupancy['retained_pct'])
        row.update(completion_metrics(raw))
        cache.write_text(json.dumps([row,hist],default=lambda v:v.item()))
    row,hist=json.loads(cache.read_text())
    row.update(step_stats(run)); row.update(utilization(row))
    cfg=yaml.safe_load((raw/'run_config.yaml').read_text())['pools']['main']['groups'][0]
    b=cfg['worker']['max_batch_tokens'];srpt=int(cfg['worker'].get('srpt',False))
    assert (int(case['mbt']),int(case['srpt']))==(b,srpt)
    assert cfg['arch']['max_batch_tokens']>=b
    assert (not row['uncovered_iters']) and row['largest_rank_prefill_tokens_max']<=b
    assert abs(row['iter_mean_ms']-row['mean_iter_ms'])<0.001
    for d in [row,*hist]:
        d.update(mbt=b,srpt=srpt)
    return row,hist

def budgets_report():
    cases=list(csv.DictReader((BASE/'cases.csv').open()))
    screen=list(csv.DictReader((BASE/'dp8_tiers.csv').open()))
    default_tp=[]
    for c in cases:
        if c['layout']=='tp8' and c['srpt']=='0' and int(c['mbt']) in (4096,8192):
            r=dict(c)
            if c['mbt']=='4096':
                raw=BASE/'runs'/'b4096_srpt0'/c['trace']/Path(c['run_dir']).name
            else:
                from grid import run_path
                raw=run_path(c['trace'],'tp8',int(c['concurrency']),int(c['dram_GB_gpu']),int(c['ssd_TB_node']))
            # The default-collective 4096 controls were initially run before the
            # 16384 profile gap was diagnosed; they are optional on a fresh replay.
            if (raw/'.complete').exists():
                r['run_dir']=str(raw.relative_to(STUDY)); default_tp.append(r)
    unique={c['run_dir']:c for c in cases+screen+default_tp}
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_data=dict(zip(unique,ex.map(measured,unique.values())))
    rows=[all_data[c['run_dir']][0] for c in cases]
    writecsv(BASE/'metrics.csv',rows)
    writecsv(BASE/'dp8_capacity_metrics.csv',[all_data[c['run_dir']][0] for c in screen])
    writecsv(BASE/'decode_batch.csv',[{'run_dir':run,**p} for run,(_,hist) in all_data.items() for p in hist])
    controls=[{'row_all_gather_backend':'mnnvl_lamport',**all_data[c['run_dir']][0]} for c in default_tp]
    controls.extend({'row_all_gather_backend':'vllm_pynccl',**r} for r in rows
                    if r['layout']=='tp8' and r['mbt'] in (4096,8192) and r['srpt']==0)
    writecsv(BASE/'tp8_backend_control.csv',controls)
    # Method frontier: maximize completed req/s and per-user speed while minimizing p90 TTFT.
    fronts=[]
    for t in LOADS:
        for c in (0,*LOADS[t]):
            candidate=[r for r in rows if r['trace']==t and (not c or r['concurrency']==c) and passing(r)]
            def dominates(a,b):
                ax=(a['method_req_s_gpu'],a['method_user_tps'],-a['method_ttft_p90_ms'])
                bx=(b['method_req_s_gpu'],b['method_user_tps'],-b['method_ttft_p90_ms'])
                return all(x>=y for x,y in zip(ax,bx)) and ax!=bx
            fronts.extend({'scope':'trace' if not c else 'load',**r} for r in candidate if not any(dominates(a,r) for a in candidate))
    writecsv(BASE/'method_frontier.csv',fronts)
    winners=[]
    switches=[]
    for t,loads in LOADS.items():
        for c in loads:
            for l in LAYOUT:
                group=[r for r in rows if (r['trace'],r['concurrency'],r['layout'])==(t,c,l)]
                off=[r for r in group if not r['srpt']]
                assert sorted(x['mbt'] for x in off)==list(budgets(l))
                on,=[r for r in group if r['srpt']]
                best_off=choose(off)
                assert best_off['mbt']==on['mbt']
                matched=[best_off,on]
                # Stable sort preserves SRPT off if the outcomes are exactly equal.
                winner=choose(matched)
                winners.append(winner)
                control,=[r for r in off if r['mbt']==8192]
                switches.append(dict(trace=t,concurrency=c,layout=l,dram_GB_gpu=on['dram_GB_gpu'],
                    ssd_TB_node=on['ssd_TB_node'],chosen_mbt=on['mbt'],selected_srpt=winner['srpt'],
                    baseline_out_tps=control['output_tps'],best_off_out_tps=best_off['output_tps'],on_out_tps=on['output_tps'],
                    off_ttft_p90_s=best_off['ttft_p90_ms']/1000,on_ttft_p90_s=on['ttft_p90_ms']/1000,
                    off_user_tps=best_off['method_user_tps'],on_user_tps=on['method_user_tps'],
                    off_req_s_gpu=best_off['method_req_s_gpu'],on_req_s_gpu=on['method_req_s_gpu'],
                    off_oversize=best_off['requests_over_pool_capacity'],on_oversize=on['requests_over_pool_capacity'],
                    off_gate=best_off['stop_reason'],on_gate=on['stop_reason']))
    writecsv(BASE/'layout_best.csv',winners);writecsv(BASE/'srpt_pairs.csv',switches)
    winners_load=[choose([r for r in winners if r['trace']==t and r['concurrency']==c]) for t,loads in LOADS.items() for c in loads]
    writecsv(BASE/'best.csv',winners_load)
    assert len(rows)==114 and len(screen)==96 and len(winners)==24
    print('Verified 114 requested budget/SRPT points, 96 DP8 capacity points, 24 matched SRPT pairs, and all rank-time/histogram inputs.')

if __name__=='__main__':
    if sys.argv[1]=='tiers': tiers()
    else: budgets_report()
