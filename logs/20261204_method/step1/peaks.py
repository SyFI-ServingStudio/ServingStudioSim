"""Separate observed peaks from sensitivity to finite-window stability cutoffs."""
import csv
from collections import defaultdict
from reduce import D,write
def main():
    groups=defaultdict(list)
    for r in csv.DictReader((D/'curves.csv').open()):
        if int(r['n']):groups[r['trace'],r['layout']].append(r)
    rows=[]
    for (t,l),group in groups.items():
        for limit in [None,15,25,35]:
            g=group if limit is None else [r for r in group if float(r['capacity_busy_pct'])>=94 and abs(float(r['half_drift_pct']))<=limit and float(r['oldest_unfinished_s'])<600]
            if not g:continue
            peak=max(float(r['req_s_gpu']) for r in g)
            winner=max(g,key=lambda r:float(r['req_s_gpu'])) if limit is None else min((r for r in g if float(r['req_s_gpu'])>=.98*peak),key=lambda r:int(r['c']))
            rows.append(dict(trace=t,layout=l,cutoff='observed max' if limit is None else limit,**{k:winner[k] for k in ['c','req_s_gpu','actual_prefill_tok_s_gpu','physical_total_tok_s_gpu','ttft_mean_s','ttft_p90_s','half_drift_pct','oldest_unfinished_s','busy_pct','capacity_busy_pct']}))
    write('peak_sensitivity.csv',rows)
if __name__=='__main__':main()
