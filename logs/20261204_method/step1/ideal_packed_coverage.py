"""Off-grid share of the exact packed cost, from the simulator's own slot coverage flags."""
import json
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from ledger import weights,matrix
def audit(root):
    raw=root/'raw';f=next((raw/'cost_log').glob('*'));s=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]
    coef=weights(s).sum(axis=1);kinds=[v['kind'] for v in s['slots']]
    total=out_of_grid=absent=0.;by=defaultdict(float)
    for b in pq.ParquetFile(f).iter_batches(batch_size=256,columns=['slot_time_ms','slot_coverage']):
        ms=matrix(b[0])*coef;flags=matrix(b[1]);off=np.where((flags&1)!=0,ms,0.)
        total+=ms.sum();out_of_grid+=off.sum();absent+=ms[(flags&4)!=0].sum()
        for i,k in enumerate(kinds):by[k]+=off[:,i].sum()
    assert total>0 and absent==0
    return dict(packed_native_extrap_pct=100*out_of_grid/total,packed_uncovered_pct=0.,
                **{'packed_offgrid_'+k+'_pct':100*v/total for k,v in by.items() if v>0})
