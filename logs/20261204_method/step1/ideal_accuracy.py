"""Audit batch fill and off-grid (simulator off_grid) shares on each realized virtual-device microbatch."""
import json,csv
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from reduce import D,LO,HI,write
from ledger import GROUPS,category,weights,matrix
def read_points(run):
    p=next((run/'raw/cost_log').glob('*'));sec=json.loads(next((run/'raw/cost_manifest').glob('*')).read_text())['sections'][0];coef=weights(sec).sum(axis=1)
    kinds=[slot['kind'] for slot in sec['slots']]
    by=defaultdict(float);allms=0.;nt=[];covered=tot=0
    for b in pq.ParquetFile(p).iter_batches(batch_size=256,columns=['wall_start_ms','total_time_ms','slot_time_ms','slot_coverage','groups']):
        t,base=b[0].to_numpy(),b[1].to_numpy();ms=base/8;ov=np.maximum(0,np.minimum(HI,t+ms)-np.maximum(LO,t))
        if not ov.any():continue
        frac=np.divide(ov,ms,out=np.zeros_like(ov),where=ms>0)
        w=matrix(b[2])*coef*frac[:,None]/8;off=np.where((matrix(b[3])&1)!=0,w,0.)
        allms+=w.sum();rows=b[4].flatten().field('prefill_tokens').to_numpy();nt+=rows[ov>0].tolist();tot+=np.sum(rows*frac);covered+=np.sum(rows*frac*(rows>=.95*65536))
        for i,k in enumerate(kinds):by[k]+=off[:,i].sum()
    return {'budget_rows':65536,'batch_p50':float(np.median(nt)),'batch_p90':float(np.quantile(nt,.9)),
            'tokens_in_near_full_pct':float(100*covered/tot),'offgrid_pct':float(100*sum(by.values())/allms),
            **{f'offgrid_{k}_pct':100*v/allms for k,v in by.items() if v>0}}
