# Per run: completed-request rate in 165-180 min vs 60-165 min (trace-exhaustion check).
import glob, sys, pyarrow.parquet as pq, pyarrow.compute as pc, numpy as np
from concurrent.futures import ProcessPoolExecutor
def f(d):
    t=pq.read_table(d+'/raw/request_slo.parquet',columns=['completed','finish_decode_time_ms'])
    x=t['finish_decode_time_ms'].to_numpy(zero_copy_only=False)[t['completed'].to_numpy(zero_copy_only=False)]
    m=x/60000; a=((m>=60)&(m<165)).sum()/105; b=((m>=165)&(m<180)).sum()/15
    return d, b/a if a else float('nan')
with ProcessPoolExecutor(64) as ex: r=sorted(ex.map(f, sorted(glob.glob('runs/*/*/*'))), key=lambda z:z[1])
for d,v in r[:8]+r[-3:]: print(f'{v:.3f} {d}')
v=np.array([z[1] for z in r]); print('n',len(v),'min',v.min().round(3),'p5',np.percentile(v,5).round(3),'median',np.median(v).round(3))
