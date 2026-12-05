"""Price the same completed requests with perfect cache residency and full 8 x 8192 row batches."""
import csv,hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from reduce import D,LO,HI,write
from ledger import GROUPS,weights,matrix
from ideal_compare import PARTS,part
from wave import runtime_for,spawn_when_available,_build_subprocess_env
N=65536
def requests(run):
    a=pq.read_table(run/'raw/request_slo.parquet',columns=['request_id','arrival_time_ms','ttft_ms','completed','declared_prefix_tokens','fresh_prompt_tokens'])
    rid,start,tt,done,prefix,fresh=[a[k].to_numpy() for k in a.column_names]
    end=start+tt;ix=np.flatnonzero(done&(end>=LO)&(end<HI))
    ix=ix[np.lexsort((rid[ix],end[ix]))]
    # All prefix hits retain the final token as a physical logits-producing input.
    empty=fresh[ix]==0;return np.maximum(0,prefix[ix].astype(np.int64)-empty),np.maximum(1,fresh[ix].astype(np.int64))
def mix(prefix,append):
    cases=[];batch=[];rows=0
    for pre,length in zip(prefix.tolist(),append.tolist()):
        while length:
            used=min(length,N-rows);batch.append([pre,used]);rows+=used;pre+=used;length-=used
            if rows==N:cases.append({'groups':[{'prefill_chunk_pairs':batch}]});batch=[];rows=0
    if rows:cases.append({'groups':[{'prefill_chunk_pairs':batch}]})
    return cases
def measure(run):
    out=D/'ideal_reference/packed'/run.parent.name/run.name;out.mkdir(parents=True,exist_ok=True)
    cache=out/'packed-cost.json'
    key=hashlib.sha256((D/'ideal_pricing.csv').read_bytes()+(run/'raw/request_slo.parquet').stat().st_mtime_ns.to_bytes(8,'little')).hexdigest()
    if cache.exists():
        obj=json.loads(cache.read_text())
        if obj['calibration_key']==key:return obj['metrics']
    prefix,append=requests(run);cases=mix(prefix,append)
    batches=out/'cases.json';batches.write_text(json.dumps(cases,separators=(',',':')))
    config=json.loads((D/'ideal_reference/native.json').read_text())
    config.update(log_dir=str(out),cases_file=str(batches));p=out/'predict.json';p.write_text(json.dumps(config))
    r=runtime_for('virtual');env=_build_subprocess_env()
    env.update(SERVINGSTUDIO_NO_GPU='1',VIBESIM_PROFILE_DB=str(D/'ideal_reference/analytic_db'),PYTHONPATH=str(r)+':'+env['PYTHONPATH'],RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (out/'predict.log').open('w') as log:
        proc=spawn_when_available([r/'target/release/simulator','timing-predict',p],log,env,r);proc.wait()
        assert proc.returncode==0,(run,out/'predict.log')
    raw=out/'raw';f=next((raw/'cost_log').glob('*'));sec=json.loads(next((raw/'cost_manifest').glob('*')).read_text())['sections'][0]
    coef=weights(sec);summ=np.zeros(len(sec['slots']));total=0.;observed=[]
    for b in pq.ParquetFile(f).iter_batches(batch_size=256,columns=['slot_time_ms','total_time_ms','groups']):
        summ+=matrix(b[0]).astype(np.float64).sum(axis=0);total+=b[1].to_numpy().sum(dtype=np.float64)
        observed.extend(b[2].flatten().field('prefill_tokens').to_numpy())
    assert observed[:-1]==[N]*(len(cases)-1) and sum(observed)==sum(append) and len(observed)==len(cases)
    norm=1000/sum(observed) # single-device ms / 8, billed at 8 GPUs per second
    group=summ@coef*norm;assert abs(group.sum()-total*norm)<.002
    worklets=np.bincount([PARTS.index(part(s)) for s in sec['slots']],weights=summ*coef.sum(axis=1)*norm,minlength=len(PARTS))
    assert group[GROUPS.index('collectives')]==0
    metrics=dict(**dict(zip(GROUPS,group)),**dict(zip(PARTS,worklets)),total=group.sum(),executed_tokens=int(sum(append)),requests=len(append),batches=len(cases),full_token_pct=100*N*(len(cases)-1)/sum(observed),rank_wait=0.,stage_bubble=0.,pipe_transfer_only=0.,idle=0.)
    cache.write_text(json.dumps(dict(calibration_key=key,metrics=metrics),default=lambda x:x.item()))
    return metrics
def main(matched=False):
    closed=D/'ideal_closed_loop_points.csv';ops=list(csv.DictReader(closed.open()))
    if matched:
        ops=list(csv.DictReader((D/'operating_points.csv').open()))
    def path(r,k):
        base='production' if matched else 'ideal';l=r['layout'] if matched else 'virtual'
        return D/'runs_verified'/base/(r['trace']+'_'+l+'_c'+r[k])
    jobs={path(r,k) for r in ops for k in ('c_lo','c_hi')};jobs=sorted(jobs,key=lambda f:(f/'raw/request_slo.parquet').stat().st_size,reverse=True)
    with ThreadPoolExecutor(12) as pool:results=dict(zip(jobs,pool.map(measure,jobs)))
    packed_coverage={}
    if not matched:
        from ideal_packed_coverage import audit
        for run in jobs:
            packed_coverage[run]=audit(D/'ideal_reference/packed'/run.parent.name/run.name)
    output=[]
    curves=list(csv.DictReader((D/"ideal_curves.csv").open()))
    for r in ops:
        w=float(r['weight_hi']);a,b=[results[path(r,k)] for k in ('c_lo','c_hi')]
        mix={k:a[k]*(1-w)+b[k]*w for k in a}
        out=dict(r)
        if not matched:
            for k in [*GROUPS,'total','executed_tokens']:out['realized_'+k]=r[k]
        out.update(mix);out.update(pricing='packed complete requests, 65536 rows, infinite HBM; timing columns from closed-loop replay',max_batch_tokens=65536)
        out['packed_service_req_s_gpu']=mix['requests']/mix['executed_tokens']*1e6/mix['total']
        if not matched:
            u,v=(packed_coverage[path(r,k)] for k in ('c_lo','c_hi'))
            out.update({k:u[k]*(1-w)+v[k]*w for k in u})
            peak=max((v for v in curves if v['trace']==r['trace']),key=lambda v:float(v['req_s_gpu']))
            kernel=next(v for v in csv.DictReader((D/'ideal_pricing.csv').open()) if v['kind']=='mega_moe' and v['rows']=='65536')
            out.update(ep1_65536_layer_ms=kernel['time_ms'],ep1_65536_price_class=kernel['price_class'],ep1_65536_price_rule=kernel['rule'],ep1_lower_anchor=kernel['measured_anchor'],ep1_upper_or_previous_anchor=kernel['second_measured_shape'])
            out.update(window_peak_req_s_gpu=peak['req_s_gpu'],window_peak_c=peak['c'],peak_half_drift_pct=peak['half_drift_pct'],
                       saturation_qualified=r['point']=='saturation',per_user_tok_s='',tpot_p90_ms='')
        output.append(out)
    write('ideal_matched.csv' if matched else 'ideal_points.csv',output)
if __name__=='__main__':
    import sys
    main('--matched' in sys.argv)
