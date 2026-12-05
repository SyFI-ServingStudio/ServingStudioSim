"""Export every additional measured key needed to cover actual owner group totals."""
import json,sys,yaml
from pathlib import Path
from wave import D,spawn_when_available,_build_subprocess_env
R=D/'runtime_wide';F=D/'wide_reference'
def gen(l,b):
    ref=D/'budget_preflight'/f'{l}_{b}';p=ref/f'predict{b}.json'
    if not p.exists():p=ref/'predict8192.json'
    cfg=json.loads(p.read_text());arch=next(iter(cfg['arch'].values()));arch['max_batch_tokens']=b
    out=F/f'{l}_{b}';out.mkdir(parents=True,exist_ok=True)
    cfg['log_dir']=str(out/'test');conf=out/'predict.json';conf.write_text(json.dumps(cfg))
    env=_build_subprocess_env();env.update(SERVINGSTUDIO_NO_GPU='1',VIBESIM_COLLECT_EXPORT=str(out/'missing.json'),PYTHONPATH=str(R)+':'+env['PYTHONPATH'])
    with (out/'export.log').open('w') as f:
        spawn_when_available([R/'target/release/simulator','timing-predict',conf],f,env,R).wait()
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    pairs=[('tp8',16384),('tp8',32768),('dp8',16384),('owner_g8',8192),('owner_g4',8192),('owner_g4',16384),('owner_g8',16384)]
    with ThreadPoolExecutor(7) as pool:list(pool.map(lambda p:gen(*p),pairs))
