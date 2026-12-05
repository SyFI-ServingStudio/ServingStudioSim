"""Seed locally distinct EP widths near the single-node-study speed target."""
from concurrent.futures import ThreadPoolExecutor
from prepare import make
from runpool import run_one
# Old g8 brackets give informative interior probe locations. Each probe is a
# full trace simulation and joins the same coordinate set as adaptive points.
tasks=[]
for ep,cs in [(16,[184,207,228]),(32,[500,571,657]),(64,[1180,1356,1450])]:
    for c in cs:
        for tr in ['agentx','v31']:tasks.append(make(tr,'owner_g8',ep,8,c,'corrected'))
with ThreadPoolExecutor(3) as pool:list(pool.map(run_one,tasks))
