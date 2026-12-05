"""Refine the first rising 1-second mean-TTFT crossing using complete Step 1 runs."""
import csv,time
from concurrent.futures import ThreadPoolExecutor
from prepare import D
from prefill import task
from runpool import run_one
with ThreadPoolExecutor(2) as ex:
    seen=set()
    while not (D/'refine.stop').exists():
        p=D/'prefill_at1s.csv'
        if p.exists():
            for r in csv.DictReader(p.open()):
                if r['bracket']!='True':continue
                a,b=int(float(r['c_low'])),int(float(r['c_high']))
                x,y=float(r['ttft_low_s']),float(r['ttft_high_s'])
                if b-a<2 or y-x<=.25:continue
                c=max(a+1,min(b-1,round(a+(1-x)/(y-x)*(b-a))))
                args=r['trace'],r['layout'],int(r['ep']),c,'corrected_prefill'
                if args not in seen:ex.submit(run_one,task(*args));seen.add(args)
        time.sleep(30)
