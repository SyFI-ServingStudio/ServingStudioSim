"""Retain the corrected EP-only calibration and activate exact projection-group budgets."""
import json,os,sys,shutil,time,difflib
from pathlib import Path
from wave import D
def applies(v,l):
    return l.startswith('owner_') or (l in ('tp8','dp8') and v.startswith('fixed_') and int(v.split('_')[1])>8192)
def main():
    archive=D/'before_projection_grid';archive.mkdir(exist_ok=True)
    prior=json.loads((D/'owner_before_grid_fix/manifest.json').read_text())
    tasks=set(map(tuple,prior))
    for r in sorted((D/'runs_verified').glob('*/*_c*')):
        t,rest=r.name.split('_',1);l,c=rest.rsplit('_c',1);v=r.parent.name
        if not applies(v,l) or v.startswith(('smoke','age_')):continue
        if (r/'success').exists():tasks.add((v,r.name))
        dst=archive/'runs'/v/r.name;dst.parent.mkdir(parents=True,exist_ok=True)
        assert not dst.exists();r.rename(dst)
    for x in (D/'budget_preflight').glob('*/selected.json'):
        l,b=x.parent.name.rsplit('_',1)
        if applies('fixed_'+b,l):
            dst=archive/'preflight'/x.parent.name;dst.parent.mkdir(exist_ok=True);x.parent.rename(dst)
    for l in ['owner_g4','owner_g8']:
        p=D/'shapes'/l
        if p.exists():
            v=archive/'shapes'/l;v.parent.mkdir(exist_ok=True);p.rename(v)
    (archive/'manifest.json').write_text(json.dumps(sorted(tasks)))
    rel='simulator/src/arch/minimax_m4_ep_moe_dspark.rs'
    a=(D/'runtime'/rel).read_text();b=(D/'runtime_wide'/rel).read_text()
    (D/'owner_projection_grid.patch').write_text(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/'+rel,'b/'+rel)))
    (D/'calibrated_wide.enabled').write_text('Calibrated owner EP and projection grids. See wide_setup.py; priced through the pricing DB (tools/m4-pricing).\n')
if __name__=='__main__':main()
