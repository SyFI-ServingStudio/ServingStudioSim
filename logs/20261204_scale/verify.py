"""Cross-check the delivered numeric tables; keep missing and infeasible coordinates explicit."""
import csv,json,math
from collections import Counter
from prepare import D,BASE,TPL
from summarize import write
def csvrows(name):return list(csv.DictReader((D/name).open()))
def key(r):return (r['trace'],r['layout'],int(r['ep']),int(r['k']),int(r['concurrency']))
def main():
    rows=csvrows('points.csv');mp={key(r):r for r in rows}
    assert len(rows)==len(mp)
    expected={(tr,l,ep,k,c) for tr in ('agentx','v31') for l in TPL for ep in (16,32,64) for k in (0,8)
              for c in set(BASE+[ep*n for n in (4,6,8,12,16,24,32,48,64)])}
    missing=sorted(expected-mp.keys())
    rank={key(r):r for r in csvrows('rank_wait.csv') if r['curve']!='step2'}
    miss_rank=set(mp)-rank.keys();no_coverage_label=[]
    for k,r in mp.items():
        assert r['status']=='ESTIMATED' and float(r['target_KV_GB'])>0
        if r['coverage_label']=='PENDING':no_coverage_label.append(k)
        if k not in rank:continue
        q=rank[k]
        assert float(q['slowest_rank_ms'])+.0001>=float(q['mean_rank_ms'])
        assert abs(float(q['between_groups_wait_pct'])+float(q['within_group_wait_pct'])-float(q['wait_share_step_pct']))<1e-5
        assert r['moe_grid_overflows'] in ('0',''),(k,r['moe_grid_overflows'])
    diff=0
    for r in csvrows('at100.csv'):
        if r['reach']!='bracket' or r['ep']=='8':continue
        a,b=[mp[r['trace'],r['layout'],int(r['ep']),int(r['k']),int(r[s])] for s in ('c_fast','c_slow')]
        assert all(t['draft_fits']=='True' and t['supply_ok']=='True' for t in (a,b))
        w=float(r['weight_slow']);assert 0<=w<=1
        assert abs((1-w)*float(a['user_tok_s'])+w*float(b['user_tok_s'])-100)<1e-7
        for col in ('out_tok_s_gpu','logical_tok_s_gpu','req_s_gpu'):
            diff=max(diff,abs((1-w)*float(a[col])+w*float(b[col])-float(r[col])))
    assert diff<1e-7
    pre=csvrows('prefill.csv');gp=csvrows('grid_audit.csv')
    pfix=csvrows('prefill_grid_changes.csv') if (D/'prefill_grid_changes.csv').exists() else []
    assert all(r['over_grid_steps']=='0' for r in pre)
    usage=csvrows('resources.csv');nmax=max(int(r['simulators']) for r in usage);mmin=min(int(r['free_GiB']) for r in usage)
    assert nmax<=20
    early=[r for r in gp if r['family'] in ('prefill','corrected_prefill') and int(r['over_grid_steps'])>0]
    repair_unique={(r['geometry'],r['trace'],r['layout'],r['ep'],r['c']) for r in pfix}
    outstanding=[(r['family'],r['trace'],r['layout'],r['ep'],r['concurrency']) for r in early if (r['family'],r['trace'],r['layout'],r['ep'],r['concurrency']) not in repair_unique]
    decode=[r for r in gp if r['task']=='decode' and r['family']!='step2']
    audit=dict(standard_grid=len(expected),standard_grid_complete=len(expected)-len(missing),other_completed_coordinates=len(mp.keys()-expected),
        missing_standard_coordinates=missing,primary_points=len(mp),missing_primary_rank=sorted(miss_rank),pending_coverage=no_coverage_label,
        no_grid_record=sum(not r['grid_cap'] for r in mp.values()),full_trace_pareto_eligible=sum(r['draft_fits']=='True' and r['supply_ok']=='True' for r in rows),
        maximum_interpolation_error=diff,prefill_primary=len(pre),old_prefill_overflow_points=len(early),old_prefill_overflow_steps=sum(int(r['over_grid_steps']) for r in early),
        old_prefill_repairs_outstanding=outstanding,decode_audited_runs=len(decode),decode_logged_grid_overflows=sum(int(r['over_grid_steps']) for r in decode),
        largest_concurrent_sim_count=nmax,lowest_observed_free_GiB=mmin)
    (D/'validation.json').write_text(json.dumps(audit,indent=2)+'\n')
    print({k:v for k,v in audit.items() if not isinstance(v,list)})
if __name__=='__main__':main()
