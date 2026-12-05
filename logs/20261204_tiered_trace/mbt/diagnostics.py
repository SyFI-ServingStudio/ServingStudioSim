"""Windowed iteration and rank-local prefill imbalance from the actual cost slots."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from metrics import LO,HI,STUDY

def rank_weights(m,nr):
    # The worktree's M4 trees have only rank Max branches, serial sums and repeats.
    # Flatten each tree twice: each physical leaf's repetition count, and each
    # leaf's weight if a rank barrier consumed the average participant's time.
    names=[s['name'] for s in m['slots']]
    scale=np.zeros(len(names)); mean=np.zeros(len(names))
    def walk(node,repeat,share):
        (kind,v),=m['nodes'][node].items()
        if kind=='Leaf':
            scale[v]=repeat;mean[v]=repeat*share;return
        children=range(v['children']['start'],v['children']['end'])
        assert kind in ('Max','Sum','Scale')
        for j in children: walk(j,repeat*v.get('n',1),share/(len(children) if kind=='Max' else 1))
    walk(0,1.,1.)
    # Attribute only leaves exclusive to prefill. Shared mixed GEMMs / query
    # quantization are left in the full rank barrier calculation below.
    groups=defaultdict(list)
    for j,k in enumerate(names):
        if k.startswith(('unified.layer_0.attn.','unified.dense_layers.attn.','unified.moe_layers.attn.')) and (
               k.endswith('.attn_prefill') or k.split('.attn.')[-1] in
               ('indexer.k_compress','indexer.logits','indexer.block_max','indexer.block_topk')):
            groups[k].append(j)
    assert len([k for k in groups if k.endswith('.attn_prefill')])==3
    att=np.zeros((len(names),nr)); idx=np.zeros_like(att)
    for k,indices in groups.items():
        assert len(indices)==nr,(k,nr,len(indices))
        w=att if k.endswith('.attn_prefill') else idx
        for rank,j in enumerate(indices): w[j,rank]=scale[j]
    return mean,att,idx

def diagnostics(raw):
    manifest=json.loads(next((raw/'cost_manifest').glob('*')).read_text())
    m,=[v for v in manifest['sections'] if v['section']=='iter']
    nr=len(json.loads((raw/'kv_cache.json').read_text())['pools'])
    mean,att,idx=rank_weights(m,nr)
    pcost=np.concatenate([mean[:,None],att,idx],axis=1)
    parts=defaultdict(list)
    cols=['wall_start_ms','groups','total_time_ms','slot_time_ms']
    for batch in pq.ParquetFile(next((raw/'cost_log').glob('*.parquet'))).iter_batches(columns=cols,batch_size=2048):
        ts=batch.column(0).to_numpy(); mask=(ts>=LO)&(ts<HI)
        if not mask.any(): continue
        g=batch.column(1);assert np.all(np.diff(g.offsets.to_numpy())==nr)
        pf=g.flatten().field('prefill_tokens').to_numpy().reshape(-1,nr)[mask].astype(float)
        slots=batch.column(3).flatten().to_numpy().reshape(len(ts),-1)[mask]
        duration=batch.column(2).to_numpy()[mask]
        # Float64 folding avoids accumulated cancellation when TP8 has zero barrier loss.
        costs=slots@pcost
        barrier=np.maximum(duration-costs[:,0],0)
        a=costs[:,1:nr+1]; ix=costs[:,nr+1:]; local=a+ix
        has=pf.max(axis=1)>0
        assert np.max(local[~has],initial=0)<1e-6, (raw,'prefill leaf active on a pure decode iteration')
        chunks=pf.max(axis=1);nrpf=np.count_nonzero(pf,axis=1)
        stages=dict(duration=duration, has=has, ranks=nrpf, chunk=chunks,
                    token_skew=chunks-pf.mean(axis=1), rank_skew=local.max(axis=1)-local.mean(axis=1),
                    rank_max=local.max(axis=1), idx_max=ix.max(axis=1), att_max=a.max(axis=1),barrier=barrier)
        for k,v in stages.items(): parts[k].append(v)
    d={k:np.concatenate(v) for k,v in parts.items()}
    has=d['has']; dur=d['duration']; assert has.any()
    def q(v,p): return float(np.percentile(v,p))
    metrics=dict(iter_mean_ms=dur.mean(dtype=float),iter_p90_ms=q(dur,90),iter_p50_ms=q(dur,50),
        prefill_iter_share_pct=100*has.mean(),prefill_gpu_time_share_pct=100*dur[has].sum(dtype=float)/dur.sum(dtype=float),
        prefill_iter_mean_ms=dur[has].mean(dtype=float),prefill_iter_p90_ms=q(dur[has],90),
        pure_decode_iter_p90_ms=q(dur[~has],90) if (~has).any() else np.nan,
        independent_attention_ranks=nr,prefill_ranks_mean_all=d['ranks'].mean(),
        prefill_ranks_mean_when_prefilling=d['ranks'][has].mean(),all_ranks_prefill_pct=100*np.mean(d['ranks']==nr),
        rank_barrier_loss_ms=d['barrier'].mean() if nr>1 else 0.,
        rank_barrier_loss_busy_pct=100*d['barrier'].sum()/dur.sum(dtype=float) if nr>1 else 0.)
    for field,key in [('chunk','largest_rank_prefill_tokens'),('token_skew','prefill_max_minus_mean_tokens'),
                      ('rank_skew','prefill_max_minus_mean_ms'),('rank_max','slowest_prefill_core_ms'),
                      ('idx_max','slowest_prefill_indexer_ms'),('att_max','slowest_prefill_attention_ms')]:
        v=d[field][has]
        metrics.update({key+'_mean':v.mean(),key+'_p90':q(v,90),key+'_p99':q(v,99),key+'_max':v.max()})
    return metrics

def utilization(row):
    with (STUDY.parents[1]/'gpu/spec.json').open() as f:
        peak=next(g['fp8_tflops'] for g in json.load(f)['gpus'] if g['name']=='B200-SXM-180GB')
    tflops=float(row['total_processed_tps'])*.132
    return dict(token_proxy_tflops_gpu=tflops,b200_dense_fp8_peak_tflops=peak,token_proxy_mfu_pct=100*tflops/peak)
