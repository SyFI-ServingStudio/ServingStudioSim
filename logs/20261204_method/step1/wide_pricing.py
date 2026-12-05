"""Materialize only uncovered large shapes in an isolated, labeled analytic price table."""
import json,shutil,sqlite3,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from ideal_pricing import project
from reduce import D,write
from profiling.db.batch import coerce_args
from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.table import ProfileRow,Table,MissingEntry
from profiling.runners.metrics import CommMetrics,ComputeMetrics
R=D/'runtime_wide';F=D/'wide_reference'
def comm_price(db,k,u,s):
    rank=s['per_rank_tokens'];n=sum(rank);dist=np.array(rank)/n;other={a:v for a,v in s.items() if a!='per_rank_tokens'}
    other.update(gpu_name=u['gpu_name'],backend=u['backend'])
    con=sqlite3.connect(db/(k+'.db'));con.row_factory=sqlite3.Row
    allrows=list(con.execute(f'SELECT * FROM {k} WHERE '+' AND '.join(a+'=?' for a in other)+' AND is_outlier=0',list(other.values())));con.close()
    candidates=[]
    for r in allrows:
        lens=json.loads(r['per_rank_tokens']);total=sum(lens)
        if total>0:candidates.append((np.abs(np.asarray(lens)/total-dist).sum(),total,r))
    assert candidates,(k,s)
    closest=min(v[0] for v in candidates)
    family=[v for v in candidates if v[0]<closest+.012]
    below=[v for v in family if v[1]<=n];above=[v for v in family if v[1]>=n]
    if below and above:
        _,a,low=max(below,key=lambda v:v[1]);_,b,high=min(above,key=lambda v:v[1]);w=0 if a==b else (n-a)/(b-a)
        ms=low['time_ms']*(1-w)+high['time_ms']*w
        alg=low['algbw_gbps']*(1-w)+high['algbw_gbps']*w;bus=low['busbw_gbps']*(1-w)+high['busbw_gbps']*w;how='interpolated measured byte ladder (same owner skew)'
    else:
        _,a,r=max(family,key=lambda v:v[1]) if below else min(family,key=lambda v:v[1])
        b=a;ms=r['time_ms']*n/a;alg=r['algbw_gbps'];bus=r['busbw_gbps'];how='constant measured wire bytes/s at closest occupancy profile'
    return CommMetrics(ms,alg,bus),n,a,b,how
def main(dst=None, outfile="wide_pricing.csv"):
    src=R/'profiling/profile_db';dst=dst or F/'analytic_db';dst.mkdir(exist_ok=True);units=defaultdict(dict)
    for p in F.glob('*/missing.json'):
        for u in json.loads(p.read_text())['units']:
            for s in u['specs']:units[(u['kernel_kind'],u['backend'],u['gpu_name'])][json.dumps(s,sort_keys=True)]=s
    kinds={k for k,_,_ in units}
    for f in src.glob('*.db'):
        target=dst/f.name
        if f.stem in kinds:
            if target.is_symlink():target.unlink()
            shutil.copyfile(f,target)
        elif not target.exists():target.symlink_to(f)
    records=[]
    for (k,be,gpu),items in units.items():
        reg=find_kernel_profiler_spec(k,be);tbl=Table(reg,dst);u=dict(kernel_kind=k,backend=be,gpu_name=gpu)
        args=[coerce_args(reg.args_schema,x) for x in items.values()]
        actual=Table(reg,src).query(args,backend=be,gpu_name=gpu);new=[]
        for s,arg,value in zip(items.values(),args,actual):
            if not isinstance(value,MissingEntry):continue
            if 'per_rank_tokens' in s:
                met,n,a,b,rule=comm_price(src,k,u,s)
            else:
                ms,fl,by,a,b,rule=project(src,k,u,s);met=ComputeMetrics(ms,fl/ms/1e9,by/ms/1e6)
                n=s.get('num_tokens',s.get('m'))
            new.append(ProfileRow(args=arg,metrics=met,gpu_name=gpu,backend=be,profiler_git_hash='analytic-m4-method-wide',profiler_run_at='2026-12-05T00:00:00+00:00',cuda_version='analytic',driver_version='analytic',backend_version='calibrated-large-shape',verified=False))
            records.append(dict(kind=k,backend=be,rows=n,measured_anchor=a,second_shape=b,time_ms=met.time_ms,rule=rule,source_spec=json.dumps(s,separators=(',',':'))))
        if new:tbl.insert(new)
    write(outfile,records)
if __name__=='__main__':main()
