"""Retain previous owner results and replay every completed coordinate against the corrected EP grid."""
import argparse,json
from pathlib import Path
from wave import D,rolling
ARCHIVE=D/'owner_before_grid_fix'
def archive():
    if (ARCHIVE/'manifest.json').exists():return
    ARCHIVE.mkdir(exist_ok=True);tasks=[]
    base=D/'runs_verified'
    for run in sorted(base.glob('*/*_owner_g[48]_c*')):
        v=run.parent.name
        if v.startswith(('smoke','age_')):continue
        p=D/'presets_verified'/f'{v}_{run.name}.yaml'
        if (run/'success').exists():
            tasks.append((v,run.name))
        dst=ARCHIVE/run.relative_to(base);dst.parent.mkdir(exist_ok=True);run.rename(dst)
    (ARCHIVE/'manifest.json').write_text(json.dumps(tasks))
    for l in ('owner_g4','owner_g8'):
        for f in (D/'budget_preflight').glob(l+'_*'):
            p=ARCHIVE/'budget_preflight'/f.name;p.parent.mkdir(exist_ok=True);f.rename(p)
def submit(mode):
    root=D/'before_projection_grid' if (D/'calibrated_wide.enabled').exists() else ARCHIVE
    allrows=json.loads((root/'manifest.json').read_text());q=[]
    for v,name in allrows:
        fixed=v.startswith('fixed_')
        if mode=='primary' and v!='production':continue
        if mode=='controls' and (fixed or v=='production'):continue
        if mode=='fixed' and not fixed:continue
        run=D/'runs_verified'/v/name;run.mkdir(parents=True,exist_ok=True)
        p=D/'presets_verified'/f'{v}_{name}.yaml'
        if fixed:
            from wave import make
            t,rest=name.split('_',1);l,c=rest.rsplit('_c',1)
            run,p=make(t,l,int(c),v,D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv'),10800000)
        q.append((run,p))
    rolling(q)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='archive':archive()
    else:submit(sys.argv[1])
