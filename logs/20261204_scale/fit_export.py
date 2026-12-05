"""Report the original EP8 length-eligible subset separately from full-workload results."""
import csv,json
from prepare import D
from summarize import write
def export():
    rows=[];ranks=[]
    for p in sorted((D/'corrected_fit').glob('*/*/metrics.json')):
        r=json.loads(p.read_text())
        target=D/'rank_all_steps/corrected_fit'/r['trace']/(p.parent.name+'.json')
        if target.exists():ranks.append({**json.loads(target.read_text()),'cohort':'fit'})
        gc=D/'grid_checks/corrected_fit'/r['trace']/(p.parent.name+'.json')
        if gc.exists():
            gz=json.loads(gc.read_text());r.update(grid_cap=gz['grid_cap'],max_logged_moe_rows=gz['max_logged_rows'],moe_grid_overflows=gz['over_grid_steps'])
        rows.append(r)
    write('fit_points.csv',rows);write('fit_rank_wait.csv',ranks)
if __name__=='__main__':export()
