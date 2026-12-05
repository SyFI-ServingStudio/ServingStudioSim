"""Fail when numerical closure, layout coverage, or published links are broken."""
import csv,re,sys,os,json
from pathlib import Path
from reduce import D
from ledger import GROUPS
def data(n):return list(csv.DictReader((D/(n+'.csv')).open()))
ops=data('operating_points');det=data('decomposition_and_tiers');curve=data('curves')
for table in [ops,det]:
    k=[(r['trace'],r['layout'],r['point']) for r in table];assert len(k)==len(set(k))
assert {(r['trace'],r['layout'],r['point']) for r in ops}=={(r['trace'],r['layout'],r['point']) for r in det}
for r in det:
    def f(k):return float(r.get(k) or 0)
    assert abs(sum(f(k) for k in GROUPS+['rank_wait','stage_bubble','pipe_transfer_only','idle'])-f('total'))<max(.001,f('total')*.00002),r
    assert abs(sum(f(k) for k in ('hbm_pct','dram_pct','ssd_pct','miss_pct'))-100)<.001
    assert f('tail_compute_lower_pct')<=f('tail_compute_pct')+.0001<=f('tail_compute_upper_pct')+.001
for p in ops:
    if p['point']=='TTFT 1 s':assert abs(float(p['ttft_mean_s'])-1)<.00001
for r in curve:
    assert r['per_user_tok_s']=='' and abs(float(r['req_s_gpu'])-int(r['n'])/57600)<1e-8
for name in ['FINAL.md','REPRODUCE.md','../step0/FINAL.md']:
    p=D/name
    for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if '://' not in link and not link.startswith('#'):assert (p.parent/link.split('#',1)[0]).is_file(),link
assert all(float(r['uncovered_kernel_gpu_pct'])==0 for r in data('coverage_and_geometry'))
expected=set(sys.argv[1:]);seen={r['layout'] for r in curve}
if expected:assert seen==expected,(seen,expected)
print(len(curve),'curve points,',len(ops),'operating points; closure, hits, shapes, time units and local links verified')
