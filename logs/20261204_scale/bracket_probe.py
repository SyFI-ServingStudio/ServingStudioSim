"""Fill the SLO-relevant loads first, using the same full-grid runs and CPU guard."""
from concurrent.futures import ThreadPoolExecutor
from prepare import make,D
from runpool import run_one
jobs=[]
for tr in ('agentx','v31'):
    for ep in (16,32,64):
        for l in ('owner_g4','dp8','tp8','owner_g8'):
            loads=([8,12,16,24] if ep==16 else [12,16,24,32]) if l!='tp8' else [1,2,4,8]
            for n in loads:jobs.append((tr,l,ep,8,n*ep))
            for c in (1,ep*2,ep*8):jobs.append((tr,l,ep,0,c))
def probe(args):run_one(make(*args,'corrected'))
with ThreadPoolExecutor(8) as pool:list(pool.map(probe,jobs))
