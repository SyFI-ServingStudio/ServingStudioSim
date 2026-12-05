"""Expose variation inside the frozen window; each row is an actual 15-minute interval."""
import csv
import numpy as np
import pyarrow.parquet as pq
from reduce import D,LO,HI,write
def windows():
    rows=[]
    for op in csv.DictReader((D/'operating_points.csv').open()):
        t,l=op['trace'],op['layout']
        for c in sorted({int(op['c_lo']),int(op['c_hi'])}):
            run=D/'runs_verified/production'/f'{t}_{l}_c{c}'
            a=pq.read_table(run/'raw/request_slo.parquet',columns=['arrival_time_ms','ttft_ms','completed','prefix_cache_hit_tokens','declared_prefix_tokens','fresh_prompt_tokens','prefill_processed'])
            arrival,ttft,done,hit,p,n,actual=(a[k].to_numpy() for k in a.column_names)
            first=arrival+ttft
            for lo in range(LO,HI,900000):
                ix=done&(first>=lo)&(first<lo+900000)
                if not ix.any():continue
                rows.append(dict(trace=t,layout=l,point=op['point'],c=c,start_min=lo//60000,n=int(ix.sum()),req_s_gpu=ix.sum()/7200,
                    ttft_mean_s=np.mean(ttft[ix])/1000,ttft_p90_s=np.quantile(ttft[ix],.9)/1000,prompt_mean=(p[ix]+n[ix]).mean(),
                    computed_mean=actual[ix].mean(),hit_pct=100*hit[ix].sum()/(p[ix]+n[ix]).sum()))
    write('quarter_hours.csv',rows)
if __name__=='__main__':windows()
