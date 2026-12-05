"""Fill smaller closed-loop loads when larger simulations are waiting for host RAM."""
from concurrent.futures import ThreadPoolExecutor
from prepare import BASE,TPL,make
from runpool import rolling
def run(ep):
    tasks=[make(tr,l,ep,k,c,'corrected') for c in BASE if c<=96 for tr in ('agentx','v31') for k in (8,0) for l in TPL]
    rolling(tasks)
with ThreadPoolExecutor(3) as pool:list(pool.map(run,(16,32,64)))
