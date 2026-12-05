"""Add one interior load to tighten each measured-side SLO bracket."""
import sys,time
from concurrent.futures import ThreadPoolExecutor
from prepare import D,make
from runpool import run_one
from summarize import summarize
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        seen=set()
        while True:
            for family in ('corrected','runs'):
                _,cross,_=summarize(family,False)
                for r in sorted(cross,key=lambda q:(q['trace']!='agentx',q['k']!=8,q['layout']!='owner_g8')):
                    if r['ep']==8 or r['reach']!='bracket' or r['speed_fast']-r['speed_slow']<=3:continue
                    a,b=sorted([r['c_fast'],r['c_slow']])
                    if b-a<2:continue
                    c=min(b-1,max(a+1,round(r['c_fast']+(r['c_slow']-r['c_fast'])*r['weight_slow'])))
                    tup=(family,r['trace'],r['layout'],r['ep'],r['k'],c)
                    if tup in seen:continue
                    seen.add(tup)
                    run=D/family/r['trace']/f"{r['layout']}_ep{r['ep']}_full_k{r['k']}_c{c}"
                    if not (run/'summary.json').exists():
                        pool.submit(run_one,make(r['trace'],r['layout'],r['ep'],r['k'],c,family))
            if (D/'refine.stop').exists():break
            time.sleep(35)
