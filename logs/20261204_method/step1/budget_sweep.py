"""Check the declared shapes first, then sweep every admitted fixed-cap operating curve."""
import os,sys,json,subprocess,yaml,argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from wave import D,make,rolling,runtime_for,spawn_when_available,_build_subprocess_env
from ledger import weights,matrix
def caps(l):
    if l=='pp8':return (1024,2048,4096,8192,16384)
    if l=='tp8' or l.startswith('cp'):return (2048,4096,8192,16384,32768)
    return (512,1024,2048,4096,8192,16384)
def verify(coord):
    l,b=coord;r=runtime_for(l,b);path=D/'budget_preflight'/f'{l}_{b}';path.mkdir(parents=True,exist_ok=True)
    receipt=path/'selected.json'
    if receipt.exists() and json.loads(receipt.read_text()).get('usable'):return coord,True
    src=D.parent/'step0/agentx_long.csv'
    folder,p=make('agentx',l,16,f'fixed_{b}',src,10800000)
    cfg=yaml.safe_load(p.read_text());arch=cfg['pools']['stage' if l=='pp8' else 'main']['groups'][0]['arch']
    n=8 if l in ('dp8','owner_g4','owner_g8') else 1
    batches=[dict(groups=[dict(prefill_chunk_pairs=([[131072,b]] if rank==0 or full else [])) for rank in range(n)],
                 **({'cp_prefix_broadcast_tokens':[131072]} if l.startswith('cp') else {})) for full in ((False,True) if n>1 else (False,))]
    (path/'cases.json').write_text(json.dumps(batches))
    native=arch['max_batch_tokens'];attempts=[];chosen=None
    choices=[native]
    # TP/DP/owner accept empirical interpolation/extrapolation on their original
    # grid. CP and PP validate node or stage bounds in the architecture itself.
    if native>8192 and not l.startswith(('cp','pp')):choices.append(8192)
    for cap in choices:
        arch['max_batch_tokens']=cap;logdir=path/f'cap{cap}';logdir.mkdir(exist_ok=True)
        config=path/f'predict{cap}.json'
        config.write_text(json.dumps(dict(arch={'iter' if l.startswith(('pp','cp')) else 'speculative_iter':arch},gpu='NVIDIA B200',log_dir=str(logdir),cases_file=str(path/'cases.json'))))
        env=_build_subprocess_env();env.update(PYTHONPATH=str(r)+':'+env['PYTHONPATH'],SERVINGSTUDIO_NO_GPU='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1')
        if r.name=='runtime_wide':env['VIBESIM_PROFILE_DB']=str(D/'wide_reference/analytic_db')
        log=logdir/'predict.log'
        with log.open('w') as f:ret=spawn_when_available([r/'target/release/simulator','timing-predict',config],f,env,r).wait()
        if ret:
            msg=' '.join(log.read_text().splitlines()[-3:])[-550:]
            attempts.append(dict(cap=cap,error=msg));continue
        raw=logdir/'raw';a=pq.read_table(next((raw/'cost_log').glob('*'))).combine_chunks()
        m=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0];coef=weights(m).sum(axis=1)
        tm=matrix(a['slot_time_ms'].chunk(0))*coef;flags=matrix(a['slot_coverage'].chunk(0))
        assert tm.sum()>0
        times=[float(np.sum(tm*((flags&bit)!=0))/tm.sum()*100) for bit in (1,2,4)]
        chosen=dict(arch_cap=cap,pricing_runtime=r.name,at_cap_extrap_pct=times[0],jit_pct=times[1],absent_pct=times[2],usable=not times[2],attempts=attempts)
        break
    if chosen is None:chosen=dict(arch_cap=None,usable=False,attempts=attempts)
    receipt.write_text(json.dumps(chosen,indent=2));print('qualified',l,b,chosen.get('arch_cap'),chosen['usable'],flush=True)
    return coord,chosen['usable']
def loads(t,l):
    if t=='agentx':
        if l=='tp8' or l.startswith('cp'):return [8,48,96,128,160,192,256,384,640,896,1280]
        if l=='pp8':return [16,96,160,224,256,320,384,512,768,1024,1536]
        return [8,48,64,80,96,112,128,160,256,512,768,1024,1536,3072]
    if l=='tp8' or l.startswith('cp'):return [32,160,256,320,384,512,640,896,1280,2048]
    return [32,256,384,512,640,768,1024,1536,2048,3072,4096,6144,8192]
def main():
    a=argparse.ArgumentParser();a.add_argument('layouts');a.add_argument('--cap',type=int,nargs='*');a.add_argument('--greedy',action='store_true');a.add_argument('--only-check',action='store_true');args=a.parse_args()
    coords=[(l,b) for l in args.layouts.split(',') for b in caps(l) if not args.cap or b in args.cap]
    with ThreadPoolExecutor(20) as ex:ready=[x for x,ok in ex.map(verify,coords) if ok]
    if args.only_check:return
    q=[]
    for l,b in ready:
        for t in ['agentx','v31']:
            src=D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv')
            for c in loads(t,l):q.append(make(t,l,c,('greedy_' if args.greedy else 'fixed_')+str(b),src,10800000))
    rolling(q)
if __name__=='__main__':main()
