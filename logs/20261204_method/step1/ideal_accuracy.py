"""Audit physical-work and analytic-grid shares on each realized virtual-device microbatch."""
import json,csv
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from reduce import D,LO,HI,write
from ledger import GROUPS,category,weights,matrix
def read_points(run):
    grid=defaultdict(list)
    for v in csv.DictReader((D/'ideal_pricing.csv').open()):
        if v.get('price_class','extrapolated')!='extrapolated':continue
        spec=json.loads(v['source_spec'])
        key=v['kind']
        grid[key].append((spec,int(v['rows']),int(v['measured_anchor']),v['rule']))
    p=next((run/'raw/cost_log').glob('*'));sec=json.loads(next((run/'raw/cost_manifest').glob('*')).read_text())['sections'][0];coef=weights(sec).sum(axis=1)
    slots={i:slot for i,slot in enumerate(sec['slots']) if slot['kind'] in grid}
    by=defaultdict(float);allms=0.;nt=[];covered=tot=0
    from functools import lru_cache
    @lru_cache(50000)
    def parse(s):
        inp=json.loads(s);return inp.get('num_tokens',inp.get('m',0))
    for b in pq.ParquetFile(p).iter_batches(batch_size=256,columns=['wall_start_ms','total_time_ms','slot_time_ms','slot_input','groups']):
        t,base=b[0].to_numpy(),b[1].to_numpy();ms=base/8;ov=np.maximum(0,np.minimum(HI,t+ms)-np.maximum(LO,t))
        if not ov.any():continue
        frac=np.divide(ov,ms,out=np.zeros_like(ov),where=ms>0)
        w=matrix(b[2])*coef*frac[:,None]/8
        allms+=w.sum();rows=b[4].flatten().field('prefill_tokens').to_numpy();nt+=rows[ov>0].tolist();tot+=np.sum(rows*frac);covered+=np.sum(rows*frac*(rows>=.95*65536))
        for idx,slot in slots.items():
            k=slot['kind'];cap=max((a for _,_,a,rule in grid[k] if rule!='measured-grid interpolation'),default=10**10)
            for j in np.flatnonzero(w[:,idx]):
                arg=b[3][int(j)].values[idx].as_py()
                if arg is not None and parse(arg)>cap:by[k]+=w[j,idx]
    return {'budget_rows':65536,'batch_p50':float(np.median(nt)),'batch_p90':float(np.quantile(nt,.9)),
            'tokens_in_near_full_pct':float(100*covered/tot),'analytic_above_anchor_pct':float(100*sum(by.values())/allms),
            **{f'analytic_{k}_pct':100*by[k]/allms for k in grid}}
