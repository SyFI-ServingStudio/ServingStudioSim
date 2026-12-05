"""Qualify full physical EP and projection-group geometry against the pricing DB (off-grid share from the simulator's own coverage flags)."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from wave import D,_build_subprocess_env,spawn_when_available,routed,pricing_env
from ledger import matrix,weights
def check(path):
    r=D/'runtime_wide';cfg=json.loads(path.read_text())
    for arch in cfg['arch'].values():routed(arch)
    root=path.parent;out=root/'qualification';cfg['log_dir']=str(out);p=root/'qualification.json';p.write_text(json.dumps(cfg))
    env=_build_subprocess_env();pricing_env(env,r);env.update(SERVINGSTUDIO_NO_GPU='1',PYTHONPATH=str(r)+':'+env['PYTHONPATH'],RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (root/'qualification.log').open('w') as f:
        proc=spawn_when_available([r/'target/release/simulator','timing-predict',p],f,env,r);proc.wait()
    if proc.returncode:raise ValueError(root)
    raw=out/'raw';f=next((raw/'cost_log').glob('*'));s=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]
    tb=pq.read_table(f,columns=['slot_time_ms','slot_coverage']).combine_chunks();time=matrix(tb[0].chunk(0))*weights(s).sum(axis=1)
    flags=matrix(tb[1].chunk(0));assert time.sum()>0
    b=int(root.name.rsplit('_',1)[1])
    receipt=dict(arch_cap=b,at_cap_extrap_pct=float(time[(flags&1)!=0].sum()/time.sum()*100),jit_pct=0.,absent_pct=float(time[(flags&4)!=0].sum()/time.sum()*100),usable=True,attempts=[],calibrated='wide',full_group_cap=True)
    assert receipt['absent_pct']==0
    (root/'selected.json').write_text(json.dumps(receipt))
if __name__=='__main__':
    with ThreadPoolExecutor(7) as ex:list(ex.map(check,sorted((D/'wide_reference').glob('*_*/predict.json'))))
