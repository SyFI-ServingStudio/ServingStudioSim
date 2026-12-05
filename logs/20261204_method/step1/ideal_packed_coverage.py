"""Attribute the exact packed cost to analytic large-row intervals and out-of-grid lookups."""
import csv,json
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pyarrow.parquet as pq
from ledger import weights,matrix
from reduce import D
@lru_cache(maxsize=100000)
def input_rows(text):
    v=json.loads(text)
    return v.get('num_tokens',v.get('m',0))
def audit(root):
    grid=defaultdict(list)
    for r in csv.DictReader((D/'ideal_pricing.csv').open()):
        if r.get('price_class','extrapolated')=='extrapolated':grid[r['kind']].append(int(r['measured_anchor']))
    raw=root/'raw';f=next((raw/'cost_log').glob('*'));s=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]
    coef=weights(s).sum(axis=1);kinds=[v['kind'] for v in s['slots']];ix=[(i,k,min(grid[k])) for i,k in enumerate(kinds) if k in grid]
    total=out_of_grid=absent=0.;estimated=defaultdict(float)
    for b in pq.ParquetFile(f).iter_batches(batch_size=256,columns=['slot_time_ms','slot_coverage','slot_input']):
        ms=matrix(b[0])*coef;flags=matrix(b[1]);total+=ms.sum();out_of_grid+=ms[(flags&1)!=0].sum();absent+=ms[(flags&4)!=0].sum()
        for i,k,end in ix:
            for j in np.flatnonzero(ms[:,i]):
                text=b[2][int(j)].values[i].as_py()
                if text and input_rows(text)>end:estimated[k]+=ms[j,i]
    assert total>0 and absent==0
    return dict(packed_native_extrap_pct=100*out_of_grid/total,packed_analytic_pct=100*sum(estimated.values())/total,packed_uncovered_pct=0.,
                **{'packed_analytic_'+k+'_pct':100*estimated[k]/total for k in grid})
