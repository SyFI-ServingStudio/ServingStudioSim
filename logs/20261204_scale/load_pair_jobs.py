"""Pair any load-ordered 100 crossing absent from the Pareto frontier."""
import time
from concurrent.futures import ThreadPoolExecutor
from load_crossings import crosses
from prepare import D,make
from runpool import run_one
from summarize import summarize
with ThreadPoolExecutor(3) as pool:
    seen=set()
    while not (D/'compare.stop').exists():
        pts,cs,_=summarize('corrected',False)
        nonfront={(r['trace'],r['layout'],r['ep'],r['k']) for r in cs if r['reach']!='bracket'}
        for r in crosses(pts):
            key=r['trace'],r['layout'],r['ep'],r['k']
            if key not in nonfront:continue
            for c in (r['c_fast'],r['c_slow']):
                job=(*key,c,'runs')
                if job not in seen:
                    seen.add(job);pool.submit(run_one,make(*job))
            a,b=r['c_fast'],r['c_slow']
            if b-a<2 or r['speed_fast']-r['speed_slow']<=3:continue
            c=min(b-1,max(a+1,round(a+r['weight_slow']*(b-a))))
            for family in ('corrected','runs'):
                job=(*key,c,family)
                if job not in seen:
                    seen.add(job);pool.submit(run_one,make(*job))
        time.sleep(30)
