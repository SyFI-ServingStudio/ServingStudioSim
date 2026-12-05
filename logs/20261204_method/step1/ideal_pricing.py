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
PEAK={'mega_moe':4.5e15,'mega_gate':2.25e15,'single_gemm':4.5e15}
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
def project(db,kind,u,spec):
    axis,rows=source_points(db,kind,u,spec);n=spec[axis]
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
    rate=PEAK.get(kind,float('inf'))
    if kind=='single_gemm' and 'bf16' in str(spec.get('dtype')):rate=2.25e15
    if af/rate>ab/HBM:
        ms=max(am+(fl-af)/rate*1000,by/HBM*1000,am)
        rule='anchored compute increment at dtype peak'
    else:
        ms=max(am,fl/rate*1000,am*by/ab if ab else 0)
        rule='anchored HBM bytes with compute roofline'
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
    records=[]
    for u in data:
        kind,backend,gpu=(u[k] for k in ('kernel_kind','backend','gpu_name'));reg=find_kernel_profiler_spec(kind,backend);tab=Table(reg,dst);out=[]
        for spec in u['specs']:
            axis,samples=source_points(source,kind,u,spec)
            target=spec[axis]
            if target in samples:continue
            ms,fl,by,a,b,rule=project(source,kind,u,spec)
            args=coerce_args(reg.args_schema,spec)
            out.append(ProfileRow(args=args,metrics=ComputeMetrics(ms,fl/ms/1e9,by/ms/1e6),gpu_name=gpu,backend=backend,
                 profiler_git_hash='analytic-m4-method-v6',profiler_run_at='2026-12-05T00:00:00+00:00',cuda_version='analytic',driver_version='analytic',backend_version='roofline-model',verified=False))
            records.append(dict(kind=kind,backend=backend,rows=target,measured_anchor=a,second_measured_shape=b,time_ms=ms,flops=fl,bytes=by,rule=rule,source_spec=json.dumps(spec,separators=(',',':'))))
        if kind=='mega_moe' and out:
            last=next(v for v in reversed(records) if v['kind']==kind)
            assert last['measured_anchor']>=8192
            assert last['time_ms']<35 and last['time_ms']>=last['flops']/4.5e15*1000
        if out:tab.insert(out)
    write('ideal_pricing.csv',records)
if __name__=='__main__':prepare()
