"""Size owner-g8's independent 32K DSpark slot pool for every admitted request."""
from pathlib import Path
import yaml
D=Path(__file__).resolve().parent
out=D/'reserve_presets'
out.mkdir(exist_ok=True)
for trace in ['agentx','v31']:
    for c in [64,72,80,88,96,128,256]:
        cfg=yaml.safe_load((D/'presets'/f'{trace}_owner_g8_full_k8.yaml').read_text())
        cfg.pop('sweep')
        cfg['workload']['max_concurrency']=c
        cfg['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb']=44-(c-64)*32768*2560/1e9
        cfg['io']['log_dir']=str(D/'reserve_runs'/trace/f'owner_g8_full_k8_c{c}')
        (out/f'{trace}_c{c}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
