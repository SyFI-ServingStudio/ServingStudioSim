"""Retry interrupted study-owned coordinates using their original configuration."""
from concurrent.futures import ThreadPoolExecutor
import time
from prepare import D
from runpool import run_one
with ThreadPoolExecutor(2) as ex:
    fut={}
    while not (D/'monitor.stop').exists():
        for r,job in list(fut.items()):
            if job.done():job.result();del fut[r]
        for m in D.glob('*/*/*/resource_retry'):
            r=m.parent;fam=r.parents[1].name
            if (r/'success').exists() or r in fut:continue
            if (r/'failure').exists() and (r/'failure').read_text().strip()=='3':continue
            p=D/('presets_'+fam)/r.parent.name/(r.name+'.yaml')
            if p.exists():fut[r]=ex.submit(run_one,(r,p))
        time.sleep(15)
