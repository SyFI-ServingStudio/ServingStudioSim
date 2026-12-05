import sys,json,yaml,os
sys.path.insert(0,'/raid/kanzhu/ServingStudio/wt-m4-pricing/tools/m4-pricing')
import export_lanes as E
from pathlib import Path
from m4_pricing import routed
p=Path('/raid/kanzhu/ServingStudio/wt-m4-method/logs/20261204_method/step2/runs/agentx/owner_g8_full_k8_c64/raw/run_config.yaml')
cfg=yaml.safe_load(p.read_text())
if 'sweep' in cfg: cfg['sweep']={k:[v[0]] if isinstance(v,list) else v for k,v in cfg['sweep'].items()}
for a in E.arch_of(cfg): routed(a)
out=Path('/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing')
rt=E.S2/'runtime'
for name,binary in (('frozen_step2',None),('rig_patched',E.RIG_S1.parent.parent.parent/'target/release/simulator' if False else Path('/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/build/step1_runtime_rig/target/release/simulator'))):
    job=E.preset_job('ep8_unchanged',name,rt,cfg,binary)
    j,rc,units=E.run(job,out)
    specs=sorted(json.dumps(s,sort_keys=True) for u in units for s in u['specs'] if u['kernel_kind']=='mega_moe')
    print(name,rc,len(specs)); open(out/'ep8_unchanged'/f'{name}.megamoe.txt','w').write('\n'.join(specs))
