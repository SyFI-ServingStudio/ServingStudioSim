"""Evaluate representative prefix/chunk pairs and recover the critical branch in every parallel section."""
import json,sys,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import yaml
from wave import R,D,_build_subprocess_env,runtime_for,spawn_when_available
from ledger import category
from reduce import write
SHAPES=[(65536,512,1),(131072,2048,1),(262144,8192,1),(458752,512,1),(131072,512,8)]
def collect(layout):
    folder=D/'shapes'/layout; folder.mkdir(parents=True,exist_ok=True)
    try:cfg=yaml.safe_load(next((D/'presets_verified').glob(f'production_agentx_{layout}_c*.yaml')).read_text())
    except StopIteration:return []
    runtime=runtime_for(layout); pp=layout=='pp8'
    arch=cfg['pools']['stage' if pp else 'main']['groups'][0]['arch'];cp=layout.startswith('cp')
    shapes=SHAPES+([(131072,8192,8)] if layout in ('owner_g8','owner_g4','dp8') else [])
    cases=[]
    for prefix,chunk,n in shapes:
        partitions=1 if pp or cp or layout=='tp8' else 8
        groups=[{'prefill_chunk_pairs':[]} for _ in range(partitions)]
        for k in range(n):groups[k%partitions]['prefill_chunk_pairs'].append([prefix,chunk])
        # A cached CP request must distribute its prefix for the first chunk.
        cases.append(dict(groups=groups,**({'cp_prefix_broadcast_tokens':[prefix]*n} if cp else {})))
    (folder/'cases.json').write_text(json.dumps(cases))
    config=folder/'config.json'
    config.write_text(json.dumps({'arch':{'iter' if pp or cp else 'speculative_iter':arch},'gpu':'NVIDIA B200','log_dir':str(folder),'cases_file':'cases.json'}))
    env=_build_subprocess_env();env.update(SERVINGSTUDIO_NO_GPU='1',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']=str(runtime)+':'+env['PYTHONPATH']
    if runtime.name=='runtime_wide':env['VIBESIM_PROFILE_DB']=str(D/'wide_reference/analytic_db')
    with (folder/'predict.log').open('w') as log:
        proc=spawn_when_available([runtime/'target/release/simulator','timing-predict',config],log,env,runtime);proc.wait()
        if proc.returncode:raise RuntimeError(folder/'predict.log')
    raw=folder/'raw';section=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]
    slots=section['slots']; rows=pq.read_table(next((raw/'cost_log').glob('*'))).to_pylist()
    results=[]
    for (prefix,chunk,n),row in zip(shapes,rows,strict=True):
        nodes=section['nodes'];paths=[]
        for node in reversed(nodes):
            op,v=next(iter(node.items()))
            if op=='Leaf':paths.append(Counter({v:1}));continue
            children=[paths[len(nodes)-1-i] for i in range(v['children']['start'],v['children']['end'])]
            if op in ('Parallel','Max'):
                assert v['overlap']==1;children=[max(children,key=lambda ch:sum(row['slot_time_ms'][i]*w for i,w in ch.items()))]
            fact=v['n'] if op=='Scale' else 1
            m=Counter()
            for ch in children:
                for i,w in ch.items():m[i]+=w*fact
            paths.append(m)
        elapsed=sum(row['slot_time_ms'][i]*w for i,w in paths[-1].items())
        assert abs(elapsed-row['total_time_ms'])<max(.001,1e-5*elapsed)
        for i,repeat in paths[-1].items():
            ms=row['slot_time_ms'][i]*repeat
            if not ms:continue
            sl=slots[i];k=sl['kind']; c=sl['kernel_config'];fl=row['slot_flops'][i];b=row['slot_bytes'][i]
            floor=None;method=''
            if k=='single_gemm':
                dt=c.get('dtype',c.get('a_dtype',''));rate=2.25e15 if 'bf16' in str(dt) or 'f16' in str(dt) else 4.5e15
                floor=max(fl/rate,b/8e12)*1000;method='cold GEMM, max(bytes/HBM, FLOP/dense peak)'
            elif k=='cute_gemm_rs':
                floor=max(fl/2.25e15,b/8e12)*1000;method='local BF16 GEMM and compulsory HBM, excludes reduce-scatter wire'
            elif k=='fixed_collective':
                inp=json.loads(row['slot_input'][i]);peer=inp['bytes_per_peer']
                wire=peer if c['operation']=='broadcast' else peer*(c['num_gpus']-1)
                floor=wire/9e11*1000;method='fixed-count peer payload / B200 one-way NVLink 900 GB/s'
            elif k in ('row_all_gather','moe_ep_reduce_scatter'):
                inp=json.loads(row['slot_input'][i]);per=inp['per_rank_tokens'];width=c['hidden_size']['value']
                floor=(sum(per)*(1-1/len(per))*width*2)/9e11*1000
                method='balanced mean BF16 rank wire payload / 900 GB/s one-way; excludes launch'
            elif k in ('deep_select_topk','candidate_block_max','qk_norm_rope_fp8_kv_write','rms_norm','silu_and_mul','clamped_swiglu'):
                floor=b/8e12*1000;method='cold materialized inputs and outputs / peak HBM'
            elif k=='mega_moe':
                floor=max(fl/4.5e15,b/8e12)*1000;method='MXFP8 activations, MXFP4 weights: FP8 compute peak and cold HBM'
            elif k=='sparse_shared_kv_mqa_attention':
                floor=fl/4.5e15*1000;method='FP8 arithmetic only; selected KV shared among rows'
            elif k=='mqa_logits_prefill_chunk':
                floor=fl/9e15*1000;method='optimistic FP4 arithmetic only'
            results.append(dict(layout=layout,prefix=prefix,chunk=chunk,requests=n,iteration_ms=elapsed,group=category(sl),
                slot=sl['name'],kernel=k,backend=(c.get('backends',[])[row['slot_backend'][i]] if 0<=row['slot_backend'][i]<len(c.get('backends',[])) else str(row['slot_backend'][i])),layers=repeat,critical_ms=ms,
                reference_floor_ms='' if floor is None else floor*repeat,reference=method,coverage_bits=row['slot_coverage'][i]))
    return results
if __name__=='__main__':
    rows=[]
    for l in sys.argv[1:]:rows.extend(collect(l))
    write('kernel_shapes'+('_cp' if sys.argv[1].startswith('cp') else '_pp' if sys.argv[1]=='pp8' else '')+'.csv',rows)
