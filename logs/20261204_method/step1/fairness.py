"""Follow the exact first-three-hour pending cohort for three more simulated hours."""
import csv,sys
import numpy as np
import pyarrow.parquet as pq
from wave import D,make,rolling
from reduce import write
coords=[('v31','tp8',c) for c in [640,896,1536,3072]]+[('agentx','tp8',c) for c in [256,768,1280]]
def go():
    rolling([make(t,l,c,'sixhour',D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv'),21600000) for t,l,c in coords])
def data():
    rows=[]
    for t,l,c in coords:
        pre=D/'runs_verified/production'/f'{t}_{l}_c{c}';post=D/'runs_verified/sixhour'/pre.name
        if not (post/'success').exists():continue
        def load(run):
            a=pq.read_table(run/'raw/request_slo.parquet',columns=['request_id','arrival_time_ms','completed','ttft_ms'])
            return {k:a[k].to_numpy() for k in a.column_names}
        a,b=load(pre),load(post);mask=(~a['completed'])&(a['arrival_time_ms']<10800000);ids=a['request_id'][mask]
        order=np.argsort(b['request_id']);j=order[np.searchsorted(b['request_id'][order],ids)]
        assert np.array_equal(b['request_id'][j],ids)
        assert np.allclose(a['arrival_time_ms'][mask],b['arrival_time_ms'][j],atol=.1)
        end=b['arrival_time_ms'][j]+b['ttft_ms'][j]
        rows.append(dict(trace=t,layout=l,c=c,at_3h=len(ids),over_60s_at_3h=int((a['arrival_time_ms'][mask]<10740000).sum()),
                         completed_by_4h=int((b['completed'][j]&(end<14400000)).sum()),completed_by_6h=int(b['completed'][j].sum()),
                         remaining_6h=int((~b['completed'][j]).sum())))
    write('fairness_followup.csv',rows)
if __name__=='__main__':
    if '--reduce' not in sys.argv:go()
    data()
