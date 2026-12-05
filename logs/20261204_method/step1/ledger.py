"""Attribute simulated GPU time from the architecture's sum/scale/rank-max tree."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from reduce import LO,HI,W
GROUPS=['MoE','GEMM','index logits','index select','MSA2 attention','collectives','KV / norm / other']
def category(slot):
    n=slot['name']; k=slot['kind']
    if '.moe.' in n or k in ('mega_gate','mega_moe'):return 'MoE'
    # fused_block_indexer_{prefill,decode} score and select in one kernel; booked as logits (the scoring share dominates)
    if k in ('mqa_logits_prefill_chunk','fused_block_indexer_prefill','fused_block_indexer_decode'):return 'index logits'
    if k in ('deep_select_topk','candidate_block_max'):return 'index select'
    if k=='sparse_shared_kv_mqa_attention':return 'MSA2 attention'
    if any(x in k for x in ('gather','scatter','all_to_all','collective','all_reduce')) and 'gemm' not in k:return 'collectives'
    if 'gemm' in k:return 'GEMM'
    return 'KV / norm / other'
def weights(section):
    nodes=section['nodes']; coeff=np.zeros((len(section['slots']),len(GROUPS))); cat=[GROUPS.index(category(s)) for s in section['slots']]
    def walk(i,scale):
        op,v=next(iter(nodes[i].items()))
        if op=='Leaf': coeff[v,cat[v]]+=scale;return
        r=range(v['children']['start'],v['children']['end'])
        if op=='Scale':scale*=v['n']
        elif op in ('Max','Parallel'):
            assert v['overlap']==1.0,(op,v)
            scale/=len(r)
        else: assert op=='Sum'
        for j in r:walk(j,scale)
    walk(0,1.)
    return coeff
def matrix(col):
    a=col.flatten().to_numpy(zero_copy_only=False)
    return a.reshape(len(col),-1)
def stage_times(run,file,with_kernels=False):
    raw=run/'raw'
    cols=['iter_id','wall_start_ms','total_time_ms','groups']
    sect=json.loads(next((raw/'cost_manifest').glob(file.stem+'.*')).read_text())['sections'][0]
    coeff=weights(sect) if with_kernels else None
    out=[]
    for b in pq.ParquetFile(file).iter_batches(batch_size=512,columns=cols+(['slot_time_ms'] if with_kernels else [])):
        start=b[1].to_numpy();wall=b[2].to_numpy()
        overlap=np.maximum(0,np.minimum(HI,start+wall)-np.maximum(LO,start))
        if not overlap.any():continue
        fraction=np.divide(overlap,wall,out=np.zeros_like(overlap),where=wall>0)
        groups=b[3]; nt=groups.flatten().field('prefill_tokens').to_numpy()
        offsets=groups.offsets.to_numpy(); cum=np.concatenate(([0],np.cumsum(nt,dtype=np.int64)))
        tok=(cum[offsets[1:]-offsets[0]]-cum[offsets[:-1]-offsets[0]])*fraction
        items=[b[0].to_numpy(),overlap,tok]
        if with_kernels:items.extend((matrix(b[4])@coeff*fraction[:,None]).T)
        mask=overlap>0
        out.append(np.column_stack(items)[mask])
    return np.vstack(out) if out else np.empty((0,3+len(GROUPS)*with_kernels))
def times_and_tokens(run,with_kernels=False):
    files=sorted((run/'raw/cost_log').glob('*.parquet'))
    if len(files)==1:return stage_times(run,files[0],with_kernels)
    assert len(files)==8
    stages=[stage_times(run,f,with_kernels) for f in files]
    concat=np.vstack(stages); ids,inverse=np.unique(concat[:,0],return_inverse=True)
    v=np.zeros((len(ids),concat.shape[1]-1))
    np.add.at(v,inverse,concat[:,1:]/8)
    return np.column_stack((ids,v))

def pipeline_activity(run):
    intervals=[];peak=0
    for f in (run/'raw/cost_log').glob('*.parquet'):
        a=pq.read_table(f,columns=['wall_start_ms','total_time_ms'])
        start=a[0].to_numpy();end=np.minimum(HI,start+a[1].to_numpy()); start=np.maximum(LO,start)
        mask=end>start; intervals.append(np.column_stack((start[mask],end[mask])))
        peak=max(peak,(end[mask]-start[mask]).sum())
    def merged_span(intervals):
        iv=np.vstack(intervals)
        if not len(iv):return 0.
        iv=iv[np.argsort(iv[:,0])];prev=np.concatenate(([-np.inf],np.maximum.accumulate(iv[:,1])[:-1]))
        return np.maximum(0,iv[:,1]-np.maximum(prev,iv[:,0])).sum()
    active=merged_span(intervals)
    a=pq.read_table(run/'raw/gpu_cluster.parquet',columns=['net_start_ms','net_end_ms','bytes'],filters=[('kind','=','pp_activation')])
    start,end,size=(a[k].to_numpy() for k in a.column_names)
    span=end-start;start=np.maximum(LO,start);end=np.minimum(HI,end);mask=end>start
    transfer_gbps_per_gpu=np.sum(size[mask]*(end[mask]-start[mask])/span[mask])/W/8/1e9
    intervals.append(np.column_stack((start[mask],end[mask])))
    return active,peak,max(0.,merged_span(intervals)-active),transfer_gbps_per_gpu
def active_kv_write(run,tokens):
    p=json.loads((run/'raw/kv_cache.json').read_text())['pools'][0]['result']
    bpt=p['bytes_at_max_model_len']/p['max_model_len']
    if '_pp8_' in run.name:
        # The limiting-stage report includes nine layers; PP8 stores all 68
        # layers once across the node. No padding/allocator writes are inferred.
        bpt=p['one_copy_bytes_at_max_model_len']/p['max_model_len']/9*68
    return tokens*bpt/W/8/1e9

def decompose(run):
    a=times_and_tokens(run,True)
    if not len(a):return {}
    sums=a.sum(axis=0); gpu=8; tokens=sums[2]; norm=gpu*1e3/tokens
    wait=sums[1]-sum(sums[3:])
    assert wait>=-1e-5*sums[1],(run,wait)
    union,_,exposed,volume=pipeline_activity(run) if '_pp' in run.name else (sums[1],sums[1],0.,0.)
    return dict(**dict(zip(GROUPS,sums[3:]*norm)),rank_wait=max(0,wait)*norm,
                stage_bubble=max(0.,union-sums[1])*norm,pipe_transfer_only=exposed*norm,pipe_send_GBps_gpu=volume,idle=max(0.,W*1000-union-exposed)*norm,
                total=gpu*W*1e6/tokens,executed_tokens=tokens,executed_kv_write_GBps_gpu=active_kv_write(run,tokens),busy_pct=100*sums[1]/(W*1000))
def tier(run):
    raw=run/'raw'
    pool={p['group_id']:p for p in json.loads((raw/'kv_cache.json').read_text())['pools']}
    # A balanced pipeline tier represents the stage-average bytes of one GPU.
    def copies(p):
        if '_cp' in run.name:return 1
        return 8 if '_pp8_' in run.name else p['attention_shards']
    req=pq.read_table(raw/'request_slo.parquet',columns=['request_id','arrival_time_ms','ttft_ms','completed','declared_prefix_tokens','fresh_prompt_tokens','prefix_cache_hit_tokens'])
    req={k:req[k].to_numpy() for k in req.column_names}
    when=req['arrival_time_ms']+req['ttft_ms']
    pick=req['completed']&(when>=LO)&(when<HI)
    total=int((req['declared_prefix_tokens'][pick]+req['fresh_prompt_tokens'][pick]).sum())
    hit=int(req['prefix_cache_hit_tokens'][pick].sum())
    if all('tiers' not in p for p in pool.values()):
        p=next(iter(pool.values())); r=p['result']
        bpt=r['per_gpu_bytes_at_max_model_len']/r['max_model_len']
        return dict(hbm_pct=100*hit/total,dram_pct=0.,ssd_pct=0.,miss_pct=100*(total-hit)/total,
                    dram_read_GBps_gpu=0.,dram_write_GBps_gpu=0.,ssd_read_GBps_gpu=0.,ssd_write_GBps_gpu=0.,
                    hbm_dma_read_GBps_gpu=0.,hbm_dma_write_GBps_gpu=0.,hbm_hit_equiv_GBps_gpu=hit*bpt*copies(p)/W/8/1e9,pcie_h2d_pct=0.,pcie_d2h_pct=0.)
    events=pq.read_table(next((raw/'prefix_cache_event').glob('*')),columns=['tier','operation','partition_id','sequence','reason','request_id','time_ms','ready_ms','hit_tokens','entry_tokens_before','entry_tokens_after'])
    reads=events.filter(pc.equal(events['reason'],'read')).sort_by([('sequence','ascending')]).to_pylist()
    credits=Counter(); byte=Counter(); channels={};last={}; allreads=Counter()
    for e in reads:
        k=e['partition_id'],e['tier'];p=pool[k[0]]; b=p['tiers']['bytes']['per_token']
        spec=next(x for x in p['tiers']['tiers'] if x['tier']==k[1]);rate=spec['read_gb_per_s']*1e6
        start=max(e['time_ms'],channels.get(k,0));end=e['ready_ms'];channels[k]=end
        loaded=round((end-start)*rate/b); allreads[k]+=loaded
        byte[k[1]+'_read']+=max(0,min(end,HI)-max(start,LO))*rate*copies(p)
        last[e['request_id']]=k[1],e['hit_tokens'],loaded
    for rid,h in zip(req['request_id'][pick],req['prefix_cache_hit_tokens'][pick]):
        if rid in last:
            t,n,m=last[rid];credits[t]+=max(0,min(int(h),n)-(n-m))
    credits['hbm']=hit-credits.total(); credits['miss']=total-hit
    assert min(credits.values())>=0
    writes=events.filter(pc.and_(pc.equal(events['operation'],'retain'),pc.not_equal(events['tier'],'hbm'))).to_pydict()
    wrsum=Counter()
    for t,part,at,pre,post in zip(*(writes[k] for k in ['tier','partition_id','time_ms','entry_tokens_before','entry_tokens_after'])):
        p=pool[part];n=max(0,post-pre);wrsum[part,t]+=n
        if LO<=at<HI:byte[t+'_write']+=n*p['tiers']['bytes']['per_token']*copies(p)
    for part,p in pool.items():
        for s in p['tiers']['tiers']:
            k=part,s['tier']; assert allreads[k]==s['loaded_tokens'],(run,k,allreads[k],s['loaded_tokens'])
            assert wrsum[k]==s['written_tokens'],(run,k,wrsum[k],s['written_tokens'])
    out={t+'_pct':100*credits[t]/total for t in ['hbm','dram','ssd','miss']}
    for t in ['dram_read','dram_write','ssd_read','ssd_write']:out[t+'_GBps_gpu']=byte[t]/W/8/1e9
    # Read-equivalent logical cache reuse. Physical HBM traffic of attention depends on selected pages.
    bpt=next(iter(pool.values()))['tiers']['bytes']['per_token'];shards=copies(next(iter(pool.values())))
    out['hbm_hit_equiv_GBps_gpu']=credits['hbm']*bpt*shards/W/8/1e9
    out['hbm_dma_read_GBps_gpu']=out['dram_write_GBps_gpu']
    out['hbm_dma_write_GBps_gpu']=out['dram_read_GBps_gpu']+out['ssd_read_GBps_gpu']
    out['pcie_h2d_pct']=100*(out['dram_read_GBps_gpu']+out['ssd_read_GBps_gpu'])/50
    out['pcie_d2h_pct']=100*out['dram_write_GBps_gpu']/50
    return out
