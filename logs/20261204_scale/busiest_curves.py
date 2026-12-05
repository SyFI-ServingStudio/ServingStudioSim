"""Use measured fused time for true-width busiest-rank histograms. Keep only the exposed NVLink increment."""
import csv,json,sqlite3
from pathlib import Path
from prepare import D
old={(int(r['ep']),int(r['tokens'])):r for r in csv.DictReader((D/'kernel_curves.csv').open())}
shapes={(int(r['ep']),int(r['tokens'])):r for r in csv.DictReader((D/'busiest_shapes.csv').open())}
specs=json.loads((D/'busiest_work.json').read_text())['units'][0]['specs']
db=sqlite3.connect(f"file:{D/'busiest_gpu/db/mega_moe.db'}?mode=ro",uri=True)
measured={(e,t,tuple(json.loads(h))):ms for e,t,h,ms in db.execute('select num_experts,num_tokens,per_slot_rows,time_ms from mega_moe')}
assert len(measured)==56
rows=[]
for s in specs:
    e,t=s['num_experts'],s['num_tokens'];ep=3072//e
    ms=measured[e,t,tuple(s['per_slot_rows'])]
    before=old[ep,t];f=float(before['exposed_share'])
    extra=ms*f*(((ep-1)/ep)/(7/8)-1)
    rows.append(dict(ep=ep,tokens=t,proxy_experts=e,local_ms=ms,rdma_ms=0,exposed_share=f,nvlink_increment_ms=extra,
        modeled_ms=ms+extra,folded_local_ms=float(before['local_ms']),folded_modeled_ms=float(before['modeled_ms']),
        time_change_pct=100*(ms/float(before['local_ms'])-1),busiest_rows=shapes[ep,t]['proxy_busiest_rows'],
        busiest_active_experts=shapes[ep,t]['proxy_active_slots'],status='ESTIMATED' if ep>8 else 'MEASURED_EP8_DIAGNOSTIC'))
with (D/'busiest_curves.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
