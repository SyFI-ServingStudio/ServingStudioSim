"""Prepare an isolated analytic pricing DB for the virtual device. Physical measurements are read-only."""
import argparse,csv,json,sqlite3,shutil,sys,datetime
from pathlib import Path
from reduce import D,write
R=D/'runtime_pp'
sys.path.insert(0,str(R))
from profiling.db.batch import coerce_args
from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.table import Table,ProfileRow
from profiling.runners.metrics import ComputeMetrics
from ideal_ep1_inputs import external
GPU=next(g for g in json.loads((R/'gpu/spec.json').read_text())['gpus'] if 'NVIDIA B200' in g['aliases'])
SUSTAINED=GPU['sustained']['tflops']
def compute_rate(kind,spec):
    if kind not in ('mega_moe','mega_gate','single_gemm'):return float('inf')
    dt=spec.get('activation_dtype',spec.get('dtype','')).lower().replace('mxfp8','fp8')
    key={'fp8_e4m3':'fp8_e4m3','bf16':'bf16','bfloat16':'bf16','nvfp4_e2m1':'nvfp4_e2m1'}[dt]
    return SUSTAINED[key]*1e12
def ep1_work(n,spec):
    h,i=spec['hidden_size'],spec['intermediate_size'];top,shared=spec['top_k'],spec['num_shared_experts']
    fl=6*h*i*n*(top+shared)
    by=spec['num_experts']*3*h*i*.5+n*top*(3*h+2*i)+3*h*i*shared+n*(3*h+2*i*shared)
    return fl,by
HBM=8e12
def source_points(db,kind,unit,spec):
    c=sqlite3.connect(db/(kind+'.db'));c.row_factory=sqlite3.Row
    axis='num_tokens' if 'num_tokens' in spec else 'm'
    keys={k:(int(v) if isinstance(v,bool) else v) for k,v in spec.items() if k not in (axis,'per_slot_rows')}
    keys.update(gpu_name=unit['gpu_name'],backend=unit['backend'])
    sql=' AND '.join(k+'=?' for k in keys)
    samples=list(c.execute(f'SELECT * FROM {kind} WHERE '+sql+' AND is_outlier=0 ORDER BY '+axis,list(keys.values())))
    c.close()
    if kind=='mega_moe':
        # Uniform-demand realizations still exhibit finite-batch sampling
        # variance. The B200 EP1 M4 family has one realization per shape.
        for n in {r[axis] for r in samples}:
            chosen=[r for r in samples if r[axis]==n]
            assert len(chosen)==1,("ambiguous routing family",n)
            assert sum(json.loads(chosen[0]['per_slot_rows']))==n*spec['top_k']
    samples={r[axis]:r for r in samples};assert samples,(kind,spec)
    return axis,samples
def work(r):
    return (r['time_ms'],r['time_ms']*r['tflops']*1e9,r['time_ms']*r['memory_bandwidth_gbps']*1e6)
def project(db,kind,u,spec,external_rows=None):
    axis,rows=source_points(db,kind,u,spec);n=spec[axis]
    if external_rows and kind=='mega_moe' and spec['ep_size']==1:
        rows=dict(rows)
        for m,t in external_rows.items():
            if m in rows:continue
            fl,by=ep1_work(m,spec)
            rows[m]={'time_ms':t,'tflops':fl/t/1e9,'memory_bandwidth_gbps':by/t/1e6}
    ns=sorted(rows);lo=max((j for j in ns if j<=n),default=ns[0]);hi=min((j for j in ns if j>=n),default=ns[-1])
    if ns[0]<=n<=ns[-1]:
        a=work(rows[lo]);b=work(rows[hi]);w=(n-lo)/(hi-lo) if hi!=lo else 0
        ms,fl,by=[x*(1-w)+y*w for x,y in zip(a,b)]
        return ms,fl,by,lo,hi,'measured-grid interpolation'
    assert n>ns[-1] and len(ns)>=2
    anchor,prev=ns[-1],ns[-2]
    am,af,ab=work(rows[anchor]);pm,pf,pb=work(rows[prev])
    delta=n-anchor
    fl=max(0,af+max(0,(af-pf)/(anchor-prev))*delta)
    by=max(0,ab+max(0,(ab-pb)/(anchor-prev))*delta)
    if kind=='mega_moe':
        fl=6*spec['hidden_size']*spec['intermediate_size']*(sum(spec['per_slot_rows'])+n*spec['num_shared_experts'])
    rate=compute_rate(kind,spec)
    if kind=='mega_moe' or af/rate>ab/HBM:
        ms=max(am+(fl-af)/rate*1000,by/HBM*1000,am)
        rule='largest measured anchor + marginal FLOPs / sustained dtype rate'
    else:
        ms=max(am+(fl-af)/rate*1000,am*by/ab if ab else 0,am)
        rule='largest measured byte-rate anchor, marginal FLOPs capped at sustained dtype rate'
    return ms,fl,by,anchor,prev,rule
def prepare(force=False):
    folder=D/'ideal_reference';source=R/'profiling/profile_db';dst=folder/'analytic_db'
    dst.mkdir(exist_ok=True)
    data=json.loads((folder/'missing.json').read_text())['units'];changed={u['kernel_kind'] for u in data}
    # Only synthetic-kind files have private copies. Other kinds refer directly
    # to measured rows and cannot receive synthetic records.
    for f in source.glob('*.db'):
        into=dst/f.name
        if f.stem in changed:
            if into.is_symlink():into.unlink()
            shutil.copyfile(f,into)
        elif not into.exists():into.symlink_to(f)
    records=[];external_rows=external()
    for u in data:
        kind,backend,gpu=(u[k] for k in ('kernel_kind','backend','gpu_name'));reg=find_kernel_profiler_spec(kind,backend);tab=Table(reg,dst);out=[]
        for spec in u['specs']:
            axis,samples=source_points(source,kind,u,spec)
            target=spec[axis]
            if target in samples:
                if kind!='mega_moe':continue
                ms,fl,by=work(samples[target]);a=b=target;rule='native registered B200 measurement'
                records.append(dict(kind=kind,backend=backend,rows=target,measured_anchor=a,second_measured_shape=b,time_ms=ms,flops=fl,bytes=by,
                     rule=rule,price_class='measured',marginal_cap_tflops='',source_spec=json.dumps(spec,separators=(',',':'))))
                continue
            ms,fl,by,a,b,rule=project(source,kind,u,spec,external_rows)
            cls='interpolated' if 'interpolation' in rule else 'extrapolated'
            if kind=='mega_moe' and target in external_rows:
                assert a==b==target;rule='direct external cold B200 EP1 median, uniform routing';cls='measured'
            elif kind=='mega_moe' and cls=='interpolated':rule='linear interpolation between native/external measured EP1 anchors'
            args=coerce_args(reg.args_schema,spec)
            out.append(ProfileRow(args=args,metrics=ComputeMetrics(ms,fl/ms/1e9,by/ms/1e6),gpu_name=gpu,backend=backend,
                 profiler_git_hash='analytic-m4-method-v6',profiler_run_at='2026-12-05T00:00:00+00:00',cuda_version='analytic',driver_version='analytic',backend_version='roofline-model',verified=False))
            records.append(dict(kind=kind,backend=backend,rows=target,measured_anchor=a,second_measured_shape=b,time_ms=ms,flops=fl,bytes=by,rule=rule,price_class=cls,marginal_cap_tflops=compute_rate(kind,spec)/1e12 if cls=='extrapolated' and kind in ('mega_moe','mega_gate','single_gemm') else '',source_spec=json.dumps(spec,separators=(',',':'))))
        if out:tab.insert(out)
    write('ideal_pricing.csv',records)
if __name__=='__main__':prepare()
