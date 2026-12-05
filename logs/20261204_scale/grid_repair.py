"""Rerun historical over-grid coordinates with a fixed binary in a new directory."""
import json,os,time
from concurrent.futures import ThreadPoolExecutor
from prepare import D,make
from prefill import task
from runpool import run_one
if __name__=='__main__':
    seen=set()
    with ThreadPoolExecutor(4) as pool:
        while True:
            for family,new in [('corrected_prefill','corrected_grid_prefill'),('prefill','folded_grid_prefill'),('corrected','corrected_grid'),('runs','before_grid')]:
                for p in (D/'grid_checks'/family).glob('*/*.json'):
                    r=json.loads(p.read_text())
                    if r['over_grid_steps']==0 or p in seen:continue
                    if 'prefill' in family:
                        pair=task(r['trace'],r['layout'],r['ep'],r['concurrency'],new)
                    else:
                        if not (D/'ownergrid_build.exit').exists():continue
                        assert (D/'ownergrid_build.exit').read_text().strip()=='0'
                        pair=make(r['trace'],r['layout'],r['ep'],r['k'],r['concurrency'],new)
                    pool.submit(run_one,pair);seen.add(p)
            if (D/'gridrepair.stop').exists():break
            time.sleep(15)
