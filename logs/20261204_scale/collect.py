"""Continuously reduce complete coordinates and recover children whose scheduler exited."""
import csv,json,os,re,shutil,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from prepare import D,S
from reduce import reduce_one
from rank_wait import reduce_rank

families=['corrected','runs']+[f'{prefix}repair{i}' for prefix in ('corrected_','') for i in (1,2,3)]
def recover(family):
    for p in (D/family).glob('*/*/summary.json'):
        run=p.parent
        if (run/'success').exists() or (run/'failure').exists():continue
        try:
            info=json.loads(p.read_text())
            if 'INFO run complete' not in (run/'stdout.log').read_text()[-1200:]:continue
            cfg=D/('presets_'+family)/run.parent.name/(run.name+'.yaml')
            if not cfg.exists():continue
            if not (run/'raw/run_config.yaml').exists():shutil.copyfile(cfg,run/'raw/run_config.yaml')
            good=info['cause']=='DurationReached' and info['sim_ms']==10800000
            (run/('success' if good else 'failure')).write_text('0' if good else '3')
        except (OSError,ValueError):continue
def collect(p):
    run=p.parent
    try:
        info=json.loads((run/'summary.json').read_text())
        if info['cause']!='DurationReached' or info['sim_ms']!=10800000:
            (run/'failure').write_text('3');p.unlink(missing_ok=True);return
        if not (run/'metrics.json').exists():reduce_one(run)
        l,ep,k,c=re.fullmatch(r'(.+)_ep(\d+)_full_k(\d+)_c(\d+)',run.name).groups()
        family=run.parent.parent.name
        target=D/'rank_all_steps'/family/run.parent.name/(run.name+'.json')
        if not target.exists():reduce_rank((run,target,run.parent.name,l,int(ep),int(k),int(c),family))
    except Exception:
        import traceback
        (run/'collect_error.txt').write_text(traceback.format_exc())
def todo():
    for family in families:
        recover(family)
        for p in (D/family).glob('*/*/success'):
            r=p.parent
            trg=D/'rank_all_steps'/family/r.parent.name/(r.name+'.json')
            if (not (r/'metrics.json').exists() or not trg.exists()) and not (r/'collect_error.txt').exists():yield p
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        while True:
            tasks=list(todo())
            for _ in pool.map(collect,tasks):pass
            if '--once' in sys.argv or (D/'collect.stop').exists():break
            time.sleep(6)
