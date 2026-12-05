"""Audit every achieved budget cell against the reported rates, kernel costs, and worker YAML."""
import csv,json
from pathlib import Path
import yaml
from budget_sweep import caps
from budget_results import LAYOUTS,SERIES,budgets
from reduce import D
from ledger import GROUPS
def read(k):return list(csv.DictReader((D/(k+'.csv')).open()))
def main():
    c=read('budget_curves');points=read('budget_points');qualified=read('budget_coverage')
    assert len(qualified)==sum(len(caps(l)) for l in LAYOUTS)
    assert len(points)==4*sum(len(budgets(l)) for l in SERIES)
    assert len({(r['trace'],r['layout'],r['budget'],r['c']) for r in c})==len(c)
    assert all(abs(float(r['req_s_gpu'])-int(r['n'])/57600)<1e-8 and not r['per_user_tok_s'] for r in c)
    expected={(r['layout'],r['budget']) for r in qualified if r['usable']=='True'}
    have={(r['layout'],r['budget']) for r in c}
    assert expected<=have,expected-have
    for l,b in expected:
        p=next((D/'presets_verified').glob(f'fixed_{b}_agentx_{l}_c*.yaml'))
        group=next(iter(yaml.safe_load(p.read_text())['pools'].values()))['groups'][0]
        w=group['worker']
        assert w['max_batch_tokens']==int(b) and all(w[k]==0 for k in ('load_budget_low_tokens','load_budget_backlog_lo_tokens','load_budget_backlog_hi_tokens'))
        assert w['srpt'] and w['force_schedule_after_ms']==10000
    for r in points:
        if not r.get('req_s_gpu'):continue
        def f(k):return float(r[k])
        assert f('req_s_gpu')>0 and f('ttft_p90_s')>0
        if r['target']=='TTFT 1 s':assert abs(f('ttft_mean_s')-1)<.00001
        assert abs(f('rank_wait')-sum(f('rank_wait_'+k) for k in ('attention','dense_mlp','other')))<max(.005,f('rank_wait')*.0001)
        assert abs(f('total')-sum(f(k) for k in GROUPS+['rank_wait','stage_bubble','pipe_transfer_only','idle']))<max(.01,f('total')*.00002)
        assert f('uncovered_kernel_gpu_pct')==0
    assert all(r['usable']=='True' for r in qualified),[r for r in qualified if r['usable']!='True']
    for r in points:
        assert int(r['tested_loads'])>=6,(r['trace'],r['layout'],r['budget'],r['tested_loads'])
        if not r.get('req_s_gpu'):
            assert r['target']=='TTFT 1 s' and int(r['min_load'])==1 and float(r['lowest_observed_mean_s'])>1,r
    print(len(c),'loads and',len(points),'budget cells verified;',len(expected),'qualified budget geometries')
if __name__=='__main__':main()
