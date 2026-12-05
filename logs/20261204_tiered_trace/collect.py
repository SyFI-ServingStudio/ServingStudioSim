"""Checkpoint per-run reductions and aggregate completed points into CSV."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from metrics import STUDY, LO, HI, compute, r1, writecsv

from method_metrics import completion_metrics

cache=STUDY/'.reductions'
cache.mkdir(exist_ok=True)
version=hashlib.sha256((STUDY/'metrics.py').read_bytes()).hexdigest()


def one(run):
    file=cache/f'{run.parent.name}_{run.name}.json'
    stamp=(run/'.complete').stat().st_mtime_ns
    data=None
    if file.exists():
        previous=json.loads(file.read_text())
        if previous['version']==version and previous['stamp']==stamp:
            data=previous['data']
            if 'method_req_s_gpu' in data[0]:
                return data
    if data is None:
        data=list(compute(run))
    occupancy=r1.kv_occupancy(run/'raw',LO,HI)
    data[0].update(hbm_used_pct=occupancy['kv_pct'],hbm_retained_pct=occupancy['retained_pct'],
                   hbm_in_use_pct=occupancy['kv_pct']-occupancy['retained_pct'])
    data[0].update(completion_metrics(run/'raw'))
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(version=version,stamp=stamp,data=data),default=lambda x:x.item()))
    tmp.replace(file)
    return json.loads(file.read_text())["data"]


def collect():
    runs=sorted(p.parent for p in (STUDY/'runs').glob('*/*/.complete'))
    with ProcessPoolExecutor(max_workers=6) as pool:
        cases=list(pool.map(one,runs))
    rows=sorted((r for r,h in cases),key=lambda r:(r['trace'],r['concurrency'],r['layout'],r['dram_GB_gpu'],r['ssd_TB_node']))
    writecsv(STUDY/'metrics.csv',rows)
    writecsv(STUDY/'decode_batch.csv',[item for _,h in cases for item in h])
    print('completed',len(rows),flush=True)
    return rows

if __name__=='__main__':
    collect()
