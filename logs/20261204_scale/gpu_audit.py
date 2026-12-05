import csv,json,sqlite3
import numpy as np
from prepare import D,R
x=R.parent/'m4-explore/x-megamoe'
def lookup(db):
    con=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
    return {(e,t,h):m for e,t,h,m in con.execute('select num_experts,num_tokens,per_slot_rows,time_ms from mega_moe')}
a=lookup(D/'gpu/db/mega_moe.db');b=lookup(x/'results/b200/db/mega_moe.db')
assert len(a)==97 and len(b)==55 and set(b)<=set(a)
err=np.array([100*(a[key]/v-1) for key,v in b.items()])
stats=dict(measured_rows=len(a),control_rows=len(b),control_signed_median_pct=float(np.median(err)),control_abs_median_pct=float(np.median(abs(err))),
           control_abs_p95_pct=float(np.percentile(abs(err),95)),control_abs_max_pct=float(max(abs(err))))
(D/'gpu_audit.json').write_text(json.dumps(stats,indent=2)+'\n')
