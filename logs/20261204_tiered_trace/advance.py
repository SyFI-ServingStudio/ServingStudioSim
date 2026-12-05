"""Select only next loads whose previous three-hour point passed both gates."""
from pathlib import Path
import sys
import csv
from metrics import STUDY, queue_metrics

step=int(sys.argv[1])
decisions=[]
for trace,low in [('agentx',64),('v31',50)]:
    for layout in ('tp8','dp8','owner_g8','owner_g4'):
        if step>=2 and layout=='dp8':
            continue
        previous=low*2**(step-1)
        raw=STUDY/'runs'/trace/f'{layout}_tier_c{previous}'/'raw'
        if not (raw.parent/'summary.json').exists():
            # A lower point that tripped a gate ends this series.
            barred=any((p:=STUDY/'runs'/trace/f'{layout}_tier_c{low*2**i}'/'raw').is_dir()
                       and (p.parent/'summary.json').exists() and queue_metrics(p)['stop_reason']
                       for i in range(step-1))
            if barred:
                continue
            raise RuntimeError(f'Missing prior result: {raw.parent}')
        gate=queue_metrics(raw)
        decisions.append(dict(trace=trace,layout=layout,concurrency=previous,**gate))
        if not gate['stop_reason']:
            print(STUDY/'presets'/f'{trace}_{layout}_tier_c{2*previous}.yaml')
if decisions:
    with (STUDY/f'gate{step}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(decisions[0]))
        w.writeheader(); w.writerows(decisions)
