"""Fold session turns into pinned-KV independent requests, as in the GLM decode study."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools/m4-pricing'))
from m4_pricing import routed

D = Path(__file__).resolve().parent
REPO = D.parents[2]
SOURCES = {
    "agentx": D.parent / "step0/agentx.csv",
    "v31": D.parent / "step0/v31.csv",
}
GB = {"tp8":44, "dp8":9, "owner_g8":44, "owner_g4":39}
# Maximum full-footprint (prompt + output + verify headroom) of a single 9 GB pool.
DP8_TOKENS = 484800
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def fold(trace, src):
    # Stable shuffle, no replacement. Reuse identical row order for both depths.
    with src.open() as f:
        rows = [(int(r['prefix_len'])+int(r['input_len']), int(r['output_len'])) for r in csv.DictReader(f)]
    random.Random(0).shuffle(rows)
    a = np.array(rows)
    data = dict(source=str(src), source_sha256=digest(src), rows=len(rows),
        mean_context=a[:,0].mean(), mean_output=a[:,1].mean(), max_context=int(a[:,0].max()),
        max_context_plus_output=int(a.sum(axis=1).max()), quantiles=np.percentile(a[:,0],[50,90,99]).tolist())
    files={}
    for cohort in ['full','fit']:
        for k in [0,8]:
            name=f'{trace}_{cohort}_k{k}'
            p=D/'traces'/f'{name}.csv'
            with p.open('w') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow(['id','input_len','output_len','arrival_time','prefix_len']+(['accept_rate'] if k else []))
                n=0
                for i,(ctx,out) in enumerate(rows):
                    if cohort=='fit' and ctx+out+8>DP8_TOKENS:
                        continue
                    w.writerow([i,1,out,n,ctx-1]+(['0.811808'] if k else []))
                    n+=1
            files[name]=dict(rows=n,sha256=digest(p))
    data['files']=files
    return data

def presets(traces):
    for trace in traces:
        for layout,gb in GB.items():
            for k in [0,8]:
                for cohort in ['full','fit']:
                    cfg=yaml.safe_load((REPO/'logs/20261204_full_trace/presets'/f'agentx_{layout}.yaml').read_text())
                    cfg.pop('analyze_subjects',None)
                    cfg['sweep']={'conc': [1,2,4,8,12,16,24,32,48,64,80,96,128,256] if layout!='dp8' or cohort=='fit' else [1,64]}
                    cfg['workload']=dict(trace_files=[str(D/'traces'/f'{trace}_{cohort}_k{k}.csv')], input_file_format='text-generation-independent',
                        input_file_tags=['speculative'] if k else [], arrival_mode='saturated',max_concurrency='${conc}',run_to_end=False,duration_ms=10800000)
                    cfg['io']=dict(log_dir=str(D/'runs'/trace/f'{layout}_{cohort}_k{k}_c{{conc}}'),cost_log_mode='stride',cost_log_stride_iterations=71,
                        log_output_token_times=True,kv_log_stride=1024,log_stage_transitions=False)
                    group=cfg['pools']['main']['groups'][0]
                    routed(group['arch']).update(draft_tokens=k,moe_path='mega_moe')
                    worker=group['worker']
                    worker.update(attn_gpu_memory_gb=gb,dram_tier_gb=150,dram_tier_gb_per_s=50,dram_tier_writes='hbm-evictions-exclusive',
                        ssd_tier_gb=2000,ssd_tier_gb_per_s=10,ssd_tier_writes='dram-evictions',kv_admission_policy='full-footprint')
                    if not k:
                        worker['type']='chunked_prefill'
                        for key in ['acceptance_seed','draft_tokens']:
                            worker.pop(key)
                    (D/'presets'/f'{trace}_{layout}_{cohort}_k{k}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
if __name__=='__main__':
    for sub in ['traces','presets']: (D/sub).mkdir(exist_ok=True)
    traces=sys.argv[1:] or list(SOURCES)
    presets(traces)
    for t in traces:
        (D/f'{t}_trace.json').write_text(json.dumps(fold(t,SOURCES[t]),indent=2)+'\n')
