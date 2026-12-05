"""Join rank and grid evidence using exactly the run version selected for the frontier."""
import json,csv
from pathlib import Path
from prepare import D
from summarize import write

def evidence(p,family):
    r=json.loads(p.read_text());key=p.parent.name+'.json';tr=p.parent.parent.name
    rank=D/'rank_all_steps'/family/tr/key
    cov=D/'coverage_runs'/family/tr/key
    grid=D/'grid_checks'/family/tr/key
    rc=json.loads(rank.read_text()) if rank.exists() else {}
    cc=json.loads(cov.read_text()) if cov.exists() else {}
    gc=json.loads(grid.read_text()) if grid.exists() else {}
    peaks=gc.get('all_steps_logged_peak')
    if peaks is None:
        import re
        log=p.parent/'stdout.log'
        if log.exists():
            ns=re.findall(rb'expert_input_peak=(\d+)',log.read_bytes())
            peaks=max(map(int,ns),default=None)
    return dict(raw_family=family,attention_slowest_rank_ms=rc.get('slowest_rank_ms'),attention_mean_rank_ms=rc.get('mean_rank_ms'),
                wait_share_step_pct=rc.get('wait_share_step_pct'),between_groups_wait_pct=rc.get('between_groups_wait_pct'),
                within_group_wait_pct=rc.get('within_group_wait_pct'),coverage_label=cc.get('coverage_label','PENDING'),
                grid_cap=gc.get('grid_cap'),max_logged_moe_rows=gc.get('max_logged_rows'),all_step_moe_peak=peaks,
                moe_grid_overflows=gc.get('over_grid_steps'),offgrid_steps=cc.get('offgrid_steps'),uncovered_steps=cc.get('uncovered_steps'))
def export():
    versions={}
    for ver in ['corrected','corrected_grid']+[f'corrected_repair{i}' for i in range(1,4)]:
        for p in (D/ver).glob('*/*/metrics.json'):versions[p.parent.parent.name,p.parent.name]=ver
    rank=[];coverage=[]
    for sub,out in [('rank_all_steps',rank),('coverage_runs',coverage)]:
        for p in (D/sub).glob('*/*/*.json'):
            ver=p.parent.parent.name
            if ver=='step2' or ver==versions.get((p.parent.name,p.stem)):
                r=json.loads(p.read_text())
                for k,v in r.items():
                    if isinstance(v,dict):r[k]=json.dumps(v,sort_keys=True,separators=(',',':'))
                out.append(r)
    sort=lambda r:(r['trace'],r['ep'],r['layout'],r['k'],r['concurrency'])
    write('rank_wait.csv',sorted(rank,key=sort));write('coverage.csv',sorted(coverage,key=sort))
if __name__=='__main__':export()
