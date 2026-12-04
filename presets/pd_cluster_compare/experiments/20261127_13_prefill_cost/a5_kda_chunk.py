"""KDA chunk_prefill per-call cost vs tokens: colo (kda_moe slot, all 8 ranks, sampled row groups) vs PD P (prefill_1)."""
import json, numpy as np, pyarrow.parquet as pq
from common import RUNS, PD, W
def collect(raw, worker, slot_pred, rgs):
    names=[x['name'] for x in json.load(open(raw/'cost_manifest'/f'worker_{worker}.json'))['sections'][0]['slots']]
    idx=[i for i,n in enumerate(names) if slot_pred(n)]
    pf=pq.ParquetFile(raw/'cost_log'/f'worker_{worker}.parquet'); X=[]
    for rg in rgs(pf.num_row_groups):
        t=pf.read_row_group(rg,columns=['wall_start_ms','slot_time_ms','slot_input'])
        w=t['wall_start_ms'].to_numpy(); ti=t['slot_time_ms'].to_pylist(); si=t['slot_input'].to_pylist()
        for k in range(len(w)):
            if not (W[0]<=w[k]<W[1]): continue
            for i in idx:
                if ti[k][i]>0:
                    d=json.loads(si[k][i]); X.append((d['num_tokens'],d['max_sequence_length'],ti[k][i]))
    return np.array(X)
out={}
for lab,raw,wk,rgs in [('colo mbt1024',RUNS['c1024_mbt1024']/'raw','main_0',lambda n: range(0,n,40)),
                       ('colo mbt2048',RUNS['c1024_mbt2048']/'raw','main_0',lambda n: range(0,n,40)),
                       ('colo mbt8192',RUNS['c1024_mbt8192']/'raw','main_0',lambda n: range(0,n,1)),
                       ('PD P',PD/'raw','prefill_1',lambda n: range(n))]:
    X=collect(raw,wk,lambda n: n.endswith('kda_moe.kda.chunk_prefill'),rgs)
    A=np.stack([np.ones(len(X)),X[:,0]],1); b=np.linalg.lstsq(A,X[:,2],rcond=None)[0]
    print(f'{lab:13s} calls {len(X):7d} mean tokens/call {X[:,0].mean():7.0f} mean us/call {X[:,2].mean()*1e3:7.1f}  ns/token {X[:,2].sum()/X[:,0].sum()*1e6:6.1f}  fit: {b[0]*1e3:.1f} us + {b[1]*1e6:.1f} ns/token')
    for lo,hi in [(0,256),(256,512),(512,1024),(1024,2048),(2048,8192),(8192,40000)]:
        s=(X[:,0]>=lo)&(X[:,0]<hi)
        if s.sum(): print(f'      tokens [{lo},{hi}) n {s.sum():6d}  ns/token {X[s,2].sum()/X[s,0].sum()*1e6:6.1f}')
