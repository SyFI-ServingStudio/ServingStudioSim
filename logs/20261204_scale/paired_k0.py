"""Compare k0 at the same target-KV budget as repaired k8 coordinates."""
import json,time
from concurrent.futures import ThreadPoolExecutor
import yaml
from prepare import D,make,budget
from runpool import run_one
from reduce import reduce_one
from summarize import summarize,write

def pair(arg):
    k8,k0=arg
    tr,l,ep,c=(k8[k] for k in ('trace','layout','ep','concurrency'))
    version='corrected_match_k0_'+str(k8['draft_slots_per_group'])
    run,p=make(tr,l,ep,0,c,version)
    source=D/k0['raw_family']/tr/run.name/'raw/run_config.yaml'
    cfg=yaml.safe_load(source.read_text())
    cfg['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb']=k8['target_KV_GB']
    cfg['io']['log_dir']=str(run);p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    run_one((run,p))
    if (run/'success').exists() and not (run/'metrics.json').exists():reduce_one(run)
def canonical():
    versions={}
    for fam in ['corrected']+[f'corrected_repair{i}' for i in range(1,4)]:
        for p in (D/fam).glob('*/*/metrics.json'):
            r=json.loads(p.read_text());r['raw_family']=fam
            versions[r['trace'],r['layout'],r['ep'],r['concurrency'],r['k']]=r
    return versions
def gather():
    pairs=[]
    for key,r in (vs:=canonical()).items():
        if r['k']!=8 or not r['supply_ok'] or not r['draft_fits'] or abs(r['target_KV_GB']-budget(r['layout'],r['ep'])[0])<.001:continue
        control=vs.get((*key[:-1],0))
        if control and control['supply_ok']:pairs.append((r,control))
    return pairs
def export():
    rows=[]
    for r,k0 in gather():
        tr,l,ep,c=(r[k] for k in ('trace','layout','ep','concurrency'))
        m=D/('corrected_match_k0_'+str(r['draft_slots_per_group']))/tr/f'{l}_ep{ep}_full_k0_c{c}'/'metrics.json'
        if not m.exists():continue
        same=json.loads(m.read_text());assert abs(same['target_KV_GB']-r['target_KV_GB'])<1e-6
        rows.append(dict(trace=tr,layout=l,ep=ep,concurrency=c,status='ESTIMATED',default_target_KV_GB=k0['target_KV_GB'],
          matched_target_KV_GB=same['target_KV_GB'],k0_default_output=k0['out_tok_s_gpu'],k0_matched_output=same['out_tok_s_gpu'],
          k0_matched_user=same['user_tok_s'],k8_output=r['out_tok_s_gpu'],k8_user=r['user_tok_s']))
    write('paired_k0.csv',rows)
if __name__=='__main__':
    import sys
    if '--export' in sys.argv:export();sys.exit()
    with ThreadPoolExecutor(2) as pool:
        seen=set()
        while not (D/'refine.stop').exists():
            for r,k0 in gather():
                key=tuple(r[k] for k in ['trace','layout','ep','concurrency','draft_slots_per_group'])
                if key not in seen:pool.submit(pair,(r,k0));seen.add(key)
            time.sleep(40)
