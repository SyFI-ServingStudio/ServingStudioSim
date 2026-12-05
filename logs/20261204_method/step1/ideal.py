"""Method v6's perfect eight-GPU scaling reference, using the measured full EP1 model on a virtual device."""
import argparse,csv,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import yaml
from reduce import D,LO,HI,W,workload,write
from ledger import GROUPS,weights,matrix
from summarize import source_data,select
from ideal_accuracy import read_points
from budget_metrics import cached
from wave import rolling,routed
def preset(t,c,version='ideal',duration=10800000):
    p=D/'presets_verified'/f'production_{t}_pp8_c128.yaml'
    yaml_cfg=yaml.safe_load(p.read_text());g=yaml_cfg['pools']['stage']['groups'][0]
    routed(g['arch']).update(pp_size=1,max_batch_tokens=65536);w=g['worker']
    for k in list(w):
        if k.startswith(('ssd_','dram_','prefix_tier_')):del w[k]
    w.update(attn_gpu_memory_gb=20_000_000,gpu_time_multiplier=.125,microbatch_split='greedy',min_microbatch_tokens=0,max_batch_tokens=65536,load_budget_low_tokens=0,load_budget_backlog_lo_tokens=0,load_budget_backlog_hi_tokens=0)
    folder=D/'runs_verified'/version/f'{t}_virtual_c{c}';folder.mkdir(parents=True,exist_ok=True)
    yaml_cfg['io']['log_dir']=str(folder)
    yaml_cfg['workload'].update(max_concurrency=c,duration_ms=duration)
    y=D/'presets_verified'/f'{version}_{folder.name}.yaml';y.write_text(yaml.safe_dump(yaml_cfg,sort_keys=False))
    return folder,y
def cost(run):
    raw=run/'raw';files=list((raw/'cost_log').glob('*'));assert len(files)==1
    f=files[0];m=json.loads((raw/'cost_manifest'/(f.stem+'.json')).read_text())['sections'][0];coeff=weights(m)
    sums=np.zeros(len(GROUPS));tokens=active=extrap=0.
    for b in pq.ParquetFile(f).iter_batches(batch_size=512,columns=['wall_start_ms','total_time_ms','slot_time_ms','groups','slot_coverage']):
        start,baseline=b[0].to_numpy(),b[1].to_numpy();physical=baseline/8
        over=np.maximum(0,np.minimum(HI,start+physical)-np.maximum(LO,start))
        frac=np.divide(over,physical,out=np.zeros_like(physical),where=physical>0)
        # Cost-log total_time_ms and slots retain unscaled single-device ms.
        scaled=matrix(b[2])*frac[:,None]/8
        sums+=scaled.sum(axis=0)@coeff
        extrap+=(scaled*((matrix(b[4])&1)!=0)).sum(axis=0)@coeff.sum(axis=1)
        nt=b[3].flatten().field('prefill_tokens').to_numpy()
        assert len(nt)==len(start)
        tokens+=nt@frac;active+=over.sum()
    assert abs(sums.sum()-active)<max(.001,.0001*active),(active,sums)
    assert sums[GROUPS.index('collectives')]<1e-7,sums
    net=raw/'gpu_cluster.parquet'
    if net.exists():assert pq.read_metadata(net).num_rows==0
    norm=8000/tokens
    return dict(**dict(zip(GROUPS,sums*norm)),total=sums.sum()*norm,rank_wait=0.,idle=0.,stage_bubble=0.,pipe_transfer_only=0.,
                active_pct=active/(W*10),executed_tokens=tokens,extrapolated_pct=extrap/sums.sum()*100)
def summarize():
    src=source_data()[0];groups={};curves=[];ops=[]
    for t in ['agentx','v31']:
        rr=[]
        for f in sorted((D/'runs_verified/ideal').glob(f'{t}_virtual_c*/success')):
            run=f.parent;r,_=workload(run,src);detail=cached(run,'ideal-cost65.json',cost);groups[t,r['c']]=detail
            r['capacity_busy_pct']=detail['active_pct'];r['half_drift_pct']=100*(r['half2_req_s_gpu']-r['half1_req_s_gpu'])/r['req_s_gpu']
            rr.append(r);curves.append({**r,**detail})
        for label,a,b,w in select(rr):
            x,y=groups[t,a['c']],groups[t,b['c']]
            for info,c in ((x,a['c']),(y,b['c'])):
                info.update(cached(D/'runs_verified/ideal'/f'{t}_virtual_c{c}','ideal-shape65.json',read_points))
            ops.append(dict(trace=t,layout='ideal',point=label,c_lo=a['c'],c_hi=b['c'],weight_hi=w,
                **{k:a[k]*(1-w)+b[k]*w for k in ['req_s_gpu','physical_total_tok_s_gpu','ttft_mean_s','ttft_p90_s']},
                **{k:x[k]*(1-w)+y[k]*w for k in x.keys()&y.keys()}))
    write('ideal_curves.csv',curves);write('ideal_closed_loop_points.csv',ops)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode');args=a.parse_args()
    if args.mode=='smoke':rolling([preset('agentx',128,'ideal_probe',60000)])
    if args.mode=='scan':
        pairs=[(t,c) for t in ('agentx','v31') for c in ([8,64,128,224,320,512,768,1024,1536,3072,5500] if t=='agentx' else [32,160,320,640,896,1280,1792,2560,4096,6144,8200])]
        rolling([preset(*p) for p in pairs])
    if args.mode=='summary':summarize()
