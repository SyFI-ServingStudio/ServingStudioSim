"""Use only grid-audited prefill results and pair grid repairs at the same load."""
import json
from prepare import D
from prefill import reduce
from summarize import write
def export():
    compare=[];primary=[]
    for initial,fix,table in [('prefill','folded_grid_prefill','before_prefill.csv'),('corrected_prefill','corrected_grid_prefill','prefill.csv')]:
        rows=[]
        for p in sorted((D/initial).glob('*/*/success')):
            base=p.parent;selected=base
            grid_path=D/'grid_checks'/initial/base.parent.name/(base.name+'.json')
            if not grid_path.exists():continue
            grid=json.loads(grid_path.read_text())
            if grid['over_grid_steps']:
                selected=D/fix/base.parent.name/base.name
                afterpath=D/'grid_checks'/fix/base.parent.name/(base.name+'.json')
                if not ((selected/'success').exists() and afterpath.exists()):continue
                after=json.loads(afterpath.read_text())
                assert after['over_grid_steps']==0 and after['grid_cap']==8192,after
            else:after=grid
            r=reduce(selected)
            r.update(grid_cap=after['grid_cap'],max_logged_moe_rows=after['max_logged_rows'],sampled_steps=after['sampled_steps'],over_grid_steps=after['over_grid_steps'],
                     raw_family=selected.parent.parent.name,duration_ms=json.loads((selected/'summary.json').read_text())['sim_ms'])
            assert r['duration_ms']==10800000 and r['over_grid_steps']==0
            rows.append(r)
            if selected!=base:
                old=reduce(base)
                compare.append(dict(geometry=initial,trace=r['trace'],layout=r['layout'],ep=r['ep'],c=r['c'],status='ESTIMATED',
                             old_cap=grid['grid_cap'],fixed_cap=after['grid_cap'],old_over_grid=grid['over_grid_steps'],fixed_over_grid=after['over_grid_steps'],
                             before_req_s_gpu=old['req_s_gpu'],after_req_s_gpu=r['req_s_gpu'],before_ttft_mean_s=old['ttft_mean_s'],after_ttft_mean_s=r['ttft_mean_s']))
        write(table,rows)
        if initial=='corrected_prefill':primary=rows
    write('prefill_grid_changes.csv',compare)
    if primary:
        from prefill_points import crossings
        crossings()
if __name__=='__main__':export()
