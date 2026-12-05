"""Check chart inputs, point counts, Pareto coordinates and fixed-setting pairs."""
import json,csv
from pathlib import Path
from collections import Counter,defaultdict
from schedule import BASE,STUDY,LOADS,LAYOUT,budgets
from diagnostics import utilization
def read(p):return list(csv.DictReader(p.open()))
rows=read(BASE/'metrics.csv');screen=read(BASE/'dp8_capacity_metrics.csv')
assert len(rows)==114 and len(screen)==96
group=defaultdict(list)
for r in rows:
    group[r['trace'],int(r['concurrency']),r['layout']].append(r)
    assert abs(float(r['token_proxy_mfu_pct'])-utilization(r)['token_proxy_mfu_pct'])<1e-7
    assert 0<=float(r['rank_barrier_loss_busy_pct'])<=100
    assert 0<=float(r['prefill_iter_share_pct'])<=100 and float(r['method_req_s_gpu'])>0
    assert abs(float(r['method_user_tps'])*float(r['method_tpot_p90_ms'])-1000)<0.001
    assert (STUDY/r['run_dir']/'.complete').exists()
    assert int(float(r['uncovered_iters']))==0
for t,loads in LOADS.items():
    for c in loads:
        for l in LAYOUT:
            g=group[t,c,l]
            assert len({(r['dram_GB_gpu'],r['ssd_TB_node']) for r in g})==1
            assert {int(r['mbt']) for r in g if r['srpt']=='0'}==set(budgets(l))
            assert sum(r['srpt']=='1' for r in g)==1
assert len(read(BASE/'layout_best.csv'))==24
assert len(read(BASE/'srpt_pairs.csv'))==24
assert len(read(STUDY/'best_all.csv'))==8
allrows=read(STUDY/'all_points.csv')
assert len({r['run_dir'] for r in allrows})==len(allrows)
hist=Counter()
for r in read(BASE/'decode_batch.csv'):hist[r['run_dir']]+=int(r['iterations'])
assert all(hist[r['run_dir']]==int(float(r['decode_iters'])) for r in rows+screen)
control=read(BASE/'tp8_backend_control.csv')
for t,loads in LOADS.items():
    for c in loads:
        pair=[r for r in control if (r['trace'],int(r['concurrency']),r['mbt'])==(t,c,'8192')]
        assert len(pair)==2
        def slots(r):
            return json.loads(next((STUDY/r['run_dir']/'raw/cost_manifest').glob('*.json')).read_text())['sections'][0]['slots']
        swapped=[a['kind'] for a,b in zip(slots(pair[0]),slots(pair[1]),strict=True) if a!=b]
        assert len(swapped)==7 and set(swapped)=={'row_all_gather'}
points=json.JSONDecoder().raw_decode((BASE/'scheduler.html').read_text().rsplit('const rows=',1)[1])[0]
assert len(points)==114
assert all(int(float(r['requests_over_pool_capacity']))==0 and not r['stop_reason'] for r in read(BASE/'method_frontier.csv'))
audit=dict(unique_runs=len(allrows),tier_iterations=sum(int(float(r['iterations'])) for r in allrows if r['study']=='capacity'),
    iterations=sum(int(float(r['iterations'])) for r in allrows),uncovered=sum(int(float(r['uncovered_iters'])) for r in allrows),
    extrapolated=sum(int(float(r['extrapolated_iters'])) for r in allrows),
    max_cost_reconcile_ms=max(float(r['max_reconcile_error_ms']) for r in allrows),
    mbt_points=len(rows),simulation_hours=3*len(allrows),dp8_capacity_points=len(screen),
    srpt_pairs=24,method_frontier_rows=len(read(BASE/'method_frontier.csv')))
mem=[r for p in BASE.glob('*.memory.csv') for r in read(p)]
audit.update(max_mbt_parallelism=max(int(r['active']) for r in mem),min_sampled_free_GiB=min(int(r['free_GiB']) for r in mem))
assert audit['max_mbt_parallelism']<=20 and audit['min_sampled_free_GiB']>200
(STUDY/'full-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(audit)
