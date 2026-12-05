"""Reconcile the owner EP kernel, its true row argument, the 64 layers and the token denominator."""
import csv,json,sqlite3
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from ledger import weights
from reduce import D,LO,HI,write
def audit(run,label,full=None):
    raw=run/'raw';m=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]
    slots={s['kind']:i for i,s in enumerate(m['slots']) if s['kind'] in ('mega_gate','mega_moe')}
    idx=slots['mega_moe'];w=weights(m);assert w[idx].sum()==w[slots['mega_gate']].sum()==64
    cap=m['slots'][idx]['kernel_config']['max_tokens_per_rank']
    path=next((raw/'cost_log').glob('*'));rows=[];ms=gate=tot=0.;ex=0;iters=0
    for b in pq.ParquetFile(path).iter_batches(batch_size=128,columns=['iter_id','groups','wall_start_ms','total_time_ms','slot_time_ms','slot_input','slot_coverage']):
        for j in range(len(b)):
            start,duration=b[2][j].as_py(),b[3][j].as_py()
            ov=max(0,min(HI,start+duration)-max(LO,start))
            if not ov:continue
            frac=ov/duration;groups=b[1][j].as_py()
            per=[g['prefill_tokens'] for g in groups]
            captured=json.loads(b[5][j].values[idx].as_py())['num_tokens']
            assert captured==max(per),(per,captured)
            mt=b[4][j].values[idx].as_py();gt=b[4][j].values[slots['mega_gate']].as_py()
            outside=b[6][j].values[idx].as_py()&1
            n=sum(per);tot+=n*frac;ms+=mt*64*frac;gate+=gt*64*frac;ex+=bool(outside);iters+=1
            if full or len(rows)<12 or (len(rows)<16 and min(per)==8192):
                sample=dict(version=label,run=run.name,iter_id=b[0][j].as_py(),window_overlap=frac,owner_rows=' '.join(map(str,per)),executed_node_tokens=n,logged_moe_rows_per_rank=captured,cache_max_rows_per_rank=cap,measured_8192_us=3385.25,log_moe_us_per_layer=mt*1000,log_gate_us_per_layer=gt*1000,moe_layers=64,extrapolated=bool(outside),step_mega_ms=mt*64,step_gate_ms=gt*64,step_moe_with_gate_ms=(mt+gt)*64,step_total_ms=duration,step_moe_gpu_s_1M=mt*64*8000/n)
                if full:full(sample)
                if len(rows)<12 or (len(rows)<16 and min(per)==8192):rows.append(sample)
    return rows,dict(version=label,run=run.name,iters=iters,extrapolated_moe_iterations=ex,executed_node_tokens=tot,moe_kernel_gpu_s_1M=ms*8000/tot,gate_gpu_s_1M=gate*8000/tot,total_moe_gpu_s_1M=(ms+gate)*8000/tot)
if __name__=='__main__':
    import sys
    rows=[];s=[]
    for arg in sys.argv[1:]:
        label,path=arg.split('=',1);r,x=audit(Path(path),label);rows+=r;s.append(x)
    write('owner_moe_steps.csv',rows);write('owner_moe_reconciliation.csv',s);print(s)
