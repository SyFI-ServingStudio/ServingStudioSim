"""Repeat the Step 2 equal-fit diagnostic on the original 14-load grid."""
import json,time
from concurrent.futures import ThreadPoolExecutor
from prepare import make,D,TPL,BASE
from runpool import run_one
from reduce import reduce_one
from rank_wait import reduce_rank
from grid_audit import grid_check
def execute(args):
    tr,l,ep,k,c=args
    run,p=make(tr,l,ep,k,c,'corrected_fit')
    run_one((run,p))
    if not (run/'success').exists():return
    if not (run/'metrics.json').exists():reduce_one(run)
    target=D/'rank_all_steps/corrected_fit'/tr/(run.name+'.json')
    if not target.exists():reduce_rank((run,target,tr,l,ep,k,c,'corrected_fit'))
    grid_check((run,tr,'corrected_fit'))
if __name__=='__main__':
    jobs=[(tr,l,ep,k,c) for c in reversed(BASE) for ep in (64,32,16) for k in (8,0) for tr in ('agentx','v31') for l in TPL]
    with ThreadPoolExecutor(3) as pool:list(pool.map(execute,jobs))
