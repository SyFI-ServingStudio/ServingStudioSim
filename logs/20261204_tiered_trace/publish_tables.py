"""Create the per-cell ledger, throughput/TTFT frontiers and matched controls."""
import csv
from collections import Counter
from itertools import product
import json

from grid import STUDY, LAYOUTS, TRACES, DRAM, SSD, COARSE
from metrics import writecsv

IDS=['trace','layout','concurrency','dram_GB_gpu','ssd_TB_node']


def read_rows():
    with (STUDY/'metrics.csv').open() as f:
        out=[]
        for r in csv.DictReader(f):
            row={}
            for k,v in r.items():
                if k in ('trace','layout','run_dir','stop_reason'):
                    row[k]=v
                elif k in ('concurrency','dram_GB_gpu','ssd_TB_node','requests_over_pool_capacity'):
                    row[k]=int(v)
                else:
                    row[k]=float(v)
            out.append(row)
    return out


def passing(r):
    return not r['stop_reason'] and not r['requests_over_pool_capacity']


def order(r):
    return (-r['output_tps'],r['ttft_p90_ms'],r['dram_GB_gpu'],r['ssd_TB_node'],r['layout'])


def front(rows, latency="ttft_p90_ms"):
    # Grouping exact ties preserves all interchangeable capacity configurations.
    return [r for r in rows if not any(
        a['output_tps']>=r['output_tps'] and a[latency]<=r[latency]
        and (a['output_tps']>r['output_tps'] or a[latency]<r[latency])
        for a in rows)]


def ledger(rows):
    by_key={tuple(r[k] for k in IDS):r for r in rows}
    assert len(by_key)==len(rows)
    records=[]
    for t,low in TRACES.items():
        for c,l,d,s in product([low*2**i for i in range(4)],LAYOUTS,DRAM,SSD):
            key=(t,l,c,d,s)
            r=by_key.get(key)
            status='simulated'
            phase='coarse' if (d,s) in COARSE else 'fine'
            reason=''
            if not r:
                smaller=[p for p in rows if p['trace']==t and p['layout']==l and
                         p['dram_GB_gpu']==d and p['ssd_TB_node']==s and p['concurrency']<c and p['stop_reason']]
                if smaller:
                    b=min(smaller,key=lambda p:p['concurrency'])
                    reason=f"c{b['concurrency']} {b['stop_reason']} (p50 {b['ttft_gate_s']:.3f} s)"
                else:
                    same=[p for p in rows if (p['trace'],p['layout'],p['concurrency'])==(t,l,c)
                          and (p['dram_GB_gpu'],p['ssd_TB_node']) in COARSE]
                    assert phase=='fine' and not any(passing(p) for p in same), key
                    reason='no passing coarse cell for this layout/load; highest capacity checked unless stopped at lower load'
                status='pruned'
            record={**dict(zip(IDS,key)), 'pass':phase,'status':status,'prune_reason':reason}
            records.append({**record,**(r if r else {k:'' for k in rows[0] if k not in IDS})})
    assert len(records)==384
    assert sum(r['pass']=='coarse' and r['status']=='simulated' for r in records)==144
    writecsv(STUDY/'cells.csv',records)
    return records


def summary_tables(rows):
    best=[]; frontier=[]
    for t,low in TRACES.items():
        own=[r for r in rows if r['trace']==t and r['layout'] in LAYOUTS]
        for i in range(4):
            c=low*2**i
            group=[r for r in own if r['concurrency']==c]
            good=[r for r in group if passing(r)]
            if not group:
                empty={k:'' for k in rows[0]}
                empty.update(trace=t,concurrency=c,stop_reason='all cells pruned at earlier loads')
                best.append({'eligible':False,**empty})
                continue
            best.append({'eligible':bool(good),**min(good or group,key=order)})
            for name,pool in [('per_load_passing',good),('per_load_all',group)]:
                for latency in ('ttft_p50_ms','ttft_p90_ms'):
                    frontier.extend({'scope':name,'latency_metric':latency,**r} for r in sorted(front(pool,latency),key=order))
        for latency in ('ttft_p50_ms','ttft_p90_ms'):
            frontier.extend({'scope':'per_trace_passing','latency_metric':latency,**r} for r in
                            sorted(front([r for r in own if passing(r)],latency),key=order))
    writecsv(STUDY/'best.csv',best)
    writecsv(STUDY/'frontier.csv',frontier)
    return best,frontier


def match(rows):
    old=STUDY.parent/'20261204_full_trace'
    baselines=list(csv.DictReader((old/'metrics.csv').open()))
    keys=['trace','layout','concurrency','kv_mode']
    with (STUDY/'inputs/round1_prefill_window.csv').open() as f:
        prefill={tuple(row[k] for k in keys):float(row['prefill_processed_tps']) for row in csv.DictReader(f)}
    records=[]
    for r in rows:
        if r['concurrency']!=TRACES[r['trace']]:
            continue
        matches=[x for x in baselines if (x['trace'],x['layout'],int(x['concurrency']))==
                 (r['trace'],r['layout'],r['concurrency'])]
        for b in matches:
            pre=prefill[tuple(b[k] for k in keys)]
            output=float(b['output_tps'])
            records.append({**{k:r[k] for k in IDS},'round1_mode':b['kv_mode'],
                 'round1_output_tps':output,'current_round1_method_output_tps':r['round1_method_output_tps'],
                 'output_ratio':r['round1_method_output_tps']/output,
                 'round1_total_processed_tps':output+pre,
                 'current_total_processed_tps':r['round1_method_output_tps']+r['prefill_processed_tps'],
                 **{f'round1_{k}':b[k] for k in ('ttft_p50_ms','ttft_p90_ms','tpot_p50_ms','tpot_p90_ms','hit_pct')},
                 **{f'current_{k}':r[k] for k in ('ttft_p50_ms','ttft_p90_ms','tpot_p50_ms','tpot_p90_ms','hit_pct')}})
    writecsv(STUDY/'round1_equal_load.csv',records)
    return records


def audit(rows,records):
    for r in rows:
        run=STUDY/r['run_dir']
        expected={}
        if r['dram_GB_gpu']:
            expected['dram']=(r['dram_GB_gpu'],50.0)
        if r['ssd_TB_node']:
            expected['ssd']=(r['ssd_TB_node']*1000/8,10.0)
        for pool in json.loads((run/'raw/kv_cache.json').read_text())['pools']:
            chain=pool.get('tiers',{})
            assert {t['tier']:(t['capacity_gb'],t['read_gb_per_s']) for t in chain.get('tiers',[])}==expected
            if expected:
                assert chain['bytes']=={'per_token':18564,'state':0}
        subs=json.loads((run/'reports/analyzer_timing.json').read_text())['subjects']
        assert {s['name'] for s in subs if s['status']=='ok'}=={'throughput','slo-general','batch','kernel-time-share'}
        assert abs(sum(r[k+'_prompt_pct'] for k in ('hbm','dram','ssd','miss'))-100)<1e-8
        assert abs(sum(r[k+'_declared_pct'] for k in ('hbm','dram','ssd','miss'))-100)<1e-8
        assert abs(sum(r[k+'_pct'] for k in ('MoE','attention','indexer','comm','other'))-100)<.001
        assert abs(r['total_processed_tps']-r['output_tps']-r['prefill_processed_tps'])<1e-6
        assert float(r['uncovered_iters'])==0,(run,'missing coverage')
        assert r['requests_over_pool_capacity']==0 or r['layout']=='dp8'
    audited={
        'simulator_commits':{'bf99a0d65935c0c297965e7e6c61537859846732':len(rows)-2,
                             'baa71d2f72c3cb0273e15802e38eb63478a23942':2},
        'srpt_off_new_binary_runs':['v31/owner_g8_d600_s64_c400','v31/owner_g4_d600_s64_c400'],
        'runs':len(rows),'cells':dict(Counter(r['status'] for r in records)),
        'supplemental_dp8':sum(r['layout']=='dp8' for r in rows),
        'iterations':int(sum(r['iterations'] for r in rows)),
        'max_cost_reconcile_ms':max(r['max_reconcile_error_ms'] for r in rows),
        'max_token_timestamp_vs_counter_delta_tps':max(abs(r['output_tps']-r['counter_tps']) for r in rows),
        'max_round1_output_method_vs_exact_pct':max(abs(r['round1_method_output_tps']/r['output_tps']-1)*100 for r in rows),
        'max_scheduled_vs_processed_input_delta_tps':max(abs(r['prefill_scheduled_tps']-r['prefill_processed_tps']) for r in rows),
        'no_coverage_iterations':int(sum(r['uncovered_iters'] for r in rows)),
        'with_extrapolation_iterations':int(sum(r['extrapolated_iters'] for r in rows)),
        'analyzer_subjects_ok':4*len(rows),
    }
    (STUDY/'audit.json').write_text(json.dumps(audited,indent=2)+'\n')
    return audited


if __name__=='__main__':
    rows=read_rows()
    records=ledger(rows)
    best,frontier=summary_tables(rows)
    match(rows)
    print(audit(rows,records))
