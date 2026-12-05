"""Paired fabric minus local at matched work. Attribute only a positive, repeatable difference."""
import csv,itertools,statistics
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def estimate():
    groups={}
    for r in csv.DictReader((D/'overlap_raw.csv').open()):
        groups.setdefault((int(r['ep']),int(r['tokens'])),{}).setdefault(int(r['rep']),{})[r['route']]=float(r['time_ms'])
    rows=[]
    for (ep,t),reps in sorted(groups.items()):
        assert len(reps)==7 and all(set(a)=={'fabric','local'} for a in reps.values())
        a=np.array([[v['local'],v['fabric']] for v in reps.values()])
        delta=a[:,1]-a[:,0]
        # A distribution-free two-sided sign test at 5% with seven pairs
        # requires a unanimous sign (p=0.015625 for seven nonzero pairs).
        exposed=float(np.median(delta)) if np.all(delta>0) else 0.
        rows.append(dict(ep=ep,tokens=t,local_ms=float(np.median(a[:,0])),fabric_ms=float(np.median(a[:,1])),
            paired_delta_ms=float(np.median(delta)),delta_min_ms=float(delta.min()),delta_max_ms=float(delta.max()),
            positive_pairs=int((delta>0).sum()),pairs=len(delta),exposed_ms=exposed,
            exposure_fraction=exposed/np.median(a[:,1]),actual_remote_fraction=(ep-1)/ep,
            volume_factor=((ep-1)/ep)/(7/8),status='ESTIMATED'))
    assert len(rows)==21
    with (D/'overlap.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows
if __name__=='__main__':estimate()
