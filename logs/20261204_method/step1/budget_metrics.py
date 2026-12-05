"""Cache each budget observation by its immutable completion receipt."""
import json,os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from wave import D
from summarize import run_info,source_data
@lru_cache(maxsize=1)
def sources():return source_data()[0]
def cached(run,name,fn):
    p=run/name
    if p.exists() and p.stat().st_mtime>=(run/'success').stat().st_mtime:
        return json.loads(p.read_text())
    obj=fn(run)
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,default=lambda a:a.item(),allow_nan=False));tmp.replace(p)
    return obj
def read_metrics(run):return cached(run,'budget-metrics.json',lambda p:run_info(p,sources())[0])
def observations(files):
    sources()
    with ThreadPoolExecutor(4) as pool:return list(pool.map(read_metrics,files))
