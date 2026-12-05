"""Rank physical costs against the full-batch ideal and identify the contributing kernels."""
from collections import defaultdict
import csv
from reduce import D,write
from ledger import GROUPS
def main():
    ideal={(r['trace'],r['point']=='TTFT 1 s'):r for r in csv.DictReader((D/'ideal_points.csv').open())}
    real=list(csv.DictReader((D/'decomposition_and_tiers.csv').open()))
    rows=[]
    for r in real:
        pair=ideal.get((r['trace'],r['point']=='TTFT 1 s'))
        if pair is None:continue
        for k in [*GROUPS,'rank_wait','stage_bubble','pipe_transfer_only','idle','total']:
            i,x=float(pair[k]),float(r[k]);delta=i-x
            rows.append(dict(trace=r['trace'],layout=r['layout'],point=r['point'],block=k,ideal_gpu_s=i,actual_gpu_s=x,
                             ideal_minus_actual=delta,ideal_above=delta>max(.05,.01*x),relative_pct=delta/x*100 if x else ''))
    write('ideal_sanity.csv',rows)
if __name__=='__main__':main()
