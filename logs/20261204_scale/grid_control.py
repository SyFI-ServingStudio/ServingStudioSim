"""Check that enlarging the owner grid preserves the measured-side decode curve."""
import json,yaml
from prepare import D,make
from runpool import rolling
from reduce import reduce_one
from summarize import write
tasks=[]
for ep in [16,32,64]:
    c=ep*12
    p=D/'runs'/'agentx'/f'owner_g8_ep{ep}_full_k8_c{c}'
    if not (p/'metrics.json').exists():continue
    run,preset=make('agentx','owner_g8',ep,8,c,'grid_verified')
    cfg=yaml.safe_load((p/'raw/run_config.yaml').read_text())
    cfg['io']['log_dir']=str(run)
    preset.write_text(yaml.safe_dump(cfg,sort_keys=False))
    tasks.append((run,preset))
rolling(tasks)
rows=[]
for run,_ in tasks:
    if not (run/'success').exists():continue
    reduce_one(run)
    old=json.loads((D/'runs'/'agentx'/run.name/'metrics.json').read_text());new=json.loads((run/'metrics.json').read_text())
    z={k:new[k] for k in ('trace','layout','ep','k','concurrency','status')}
    for key in ['user_tok_s','out_tok_s_gpu','req_s_gpu','logical_tok_s_gpu']:
        diff=new[key]-old[key];z[key+'_difference']=diff
        assert abs(diff)<1e-7,(run,key,diff)
    rows.append(z)
write('grid_decode_control.csv',rows)
