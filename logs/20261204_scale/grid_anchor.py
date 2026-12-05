"""Logged per-layer MegaMoE time at the largest measured input beside the old
curve-bridge value. The bridge is gone (the runs price from the pricing DB and the
simulator cache), so this records the difference instead of asserting equality."""
import json,csv
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from prepare import D
from summarize import write
rows=[]
for family,curve in [('folded_grid_prefill','kernel_curves.csv'),('corrected_grid_prefill','busiest_curves.csv')]:
    ref={int(z['ep']):float(z['modeled_ms']) for z in csv.DictReader((D/curve).open()) if z['tokens']=='8192'}
    for p in sorted((D/family).glob('*/*/success')):
        run=p.parent
        g=D/'grid_checks'/family/run.parent.name/(run.name+'.json')
        if not g.exists():continue
        info=json.loads(g.read_text())
        if info['max_logged_rows']!=8192:continue
        raw=run/'raw';manifest=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]['slots']
        slot=next(i for i,s in enumerate(manifest) if s['kind']=='mega_moe')
        vals=[]
        for f in (raw/'cost_log').glob('*.parquet'):
            for b in pq.ParquetFile(f).iter_batches(columns=['slot_input','slot_time_ms'],batch_size=64):
                args,dt=b.columns
                x=pc.take(args.values,pa.array(args.offsets.to_numpy()[:-1]+slot)).to_pylist()
                mask=np.array([json.loads(s)['num_tokens']==8192 for s in x])
                vals.extend(pc.take(dt.values,pa.array(dt.offsets.to_numpy()[:-1]+slot)).to_numpy()[mask])
        expected=ref[info['ep']]
        err=float(np.max(np.abs(np.asarray(vals,dtype=np.float64)-expected)))
        rows.append({**{k:info[k] for k in ('family','trace','layout','ep','concurrency','status')},'tokens':8192,
                     'sampled_steps':len(vals),'old_curve_ms':expected,'logged_ms':float(vals[0]),'max_abs_diff_ms':err})
write('grid_8192_check.csv',rows)
