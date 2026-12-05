"""Bound time in virtual interpolation cells whose table contains an analytically priced endpoint."""
import csv,json
from functools import lru_cache
import numpy as np
import pyarrow.parquet as pq
from ledger import matrix,weights
from reduce import D,LO,HI
@lru_cache(maxsize=100000)
def rows(arg):
    x=json.loads(arg)
    if 'per_rank_tokens' in x:return sum(x['per_rank_tokens'])
    return x.get('num_tokens',x.get('m',0))
def physical(p):
    l=p.name.split('_',1)[1].rsplit('_c',1)[0];v=p.parent.name
    return l.startswith('owner_') or (l in ('tp8','dp8') and v.startswith('fixed_') and int(v.split('_')[1])>8192)
def calc(run):
    if not (D/'calibrated_wide.enabled').exists() or not physical(run):return dict(analytic_grid=False,analytic_candidate_gpu_pct=0.,analytic_kinds='')
    entries=list(csv.DictReader((D/'wide_pricing.csv').open()))
    for e in entries:e['spec']=json.loads(e['source_spec'])
    num=den=0.;kinds=set()
    for f in (run/'raw/cost_log').glob('*'):
        sec=json.loads((run/'raw/cost_manifest'/(f.stem+'.json')).read_text())['sections'][0];coef=weights(sec).sum(axis=1);lookup=[]
        for i,s in enumerate(sec['slots']):
            cfg={k:(v.get('value') if isinstance(v,dict) and 'value' in v else v) for k,v in s['kernel_config'].items()}
            matches=[e for e in entries if e['kind']==s['kind'] and all(cfg[k]==v for k,v in e['spec'].items() if k in cfg and k not in ('num_tokens','m','per_rank_tokens','per_slot_rows'))]
            if matches:
                # Same backend/geometry may contain multiple rank skews. Include
                # every actual lookup above the earliest affected interval.
                threshold=min(min(int(e['rows']),int(e['measured_anchor'])) for e in matches)
                lookup.append((i,threshold,s['kind']))
        for b in pq.ParquetFile(f).iter_batches(batch_size=256,columns=['wall_start_ms','total_time_ms','slot_time_ms','slot_input']):
            t,ms=b[0].to_numpy(),b[1].to_numpy();over=np.maximum(0,np.minimum(HI,t+ms)-np.maximum(LO,t))
            if not over.any():continue
            w=matrix(b[2])*coef*np.divide(over,ms,out=np.zeros_like(ms),where=ms>0)[:,None]
            den+=w.sum()
            for i,limit,k in lookup:
                for j in np.flatnonzero(w[:,i]):
                    arg=b[3][int(j)].values[i].as_py()
                    if arg and rows(arg)>limit:
                        num+=w[j,i];kinds.add(k)
    return dict(analytic_grid=True,analytic_candidate_gpu_pct=100*num/den,analytic_kinds=' '.join(sorted(kinds)))
