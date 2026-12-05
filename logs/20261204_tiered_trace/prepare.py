"""Expand the round-one base configs at each requested concurrency."""
from pathlib import Path
import yaml

root = Path(__file__).resolve().parent
base = root / 'inputs'
ref = base / 'glm53_dp8.yaml'
reference = yaml.safe_load(ref.read_text())['pools']['main']['groups'][0]['worker']
tier_keys = {k:v for k,v in reference.items() if k.startswith(('dram_tier','ssd_tier','prefix_tier'))}
(root/'presets').mkdir(exist_ok=True)
for trace, low in [('agentx',64),('v31',50)]:
    for layout in ('tp8','dp8','owner_g8','owner_g4'):
        for step in range(2 if layout=='dp8' else 4):
            for mode in (('tier','control') if step == 0 else ('tier',)):
                load = low * 2**step
                sample = base / f'{trace}_{layout}.yaml'
                cfg = yaml.safe_load(sample.read_text())
                cfg['workload']['max_concurrency'] = load
                run = f'{layout}_{mode}_c{load}'
                cfg['io'].update(log_dir=str(root/'runs'/trace/run),log_output_token_times=True)
                if mode == 'tier':
                    cfg['pools']['main']['groups'][0]['worker'].update(tier_keys)
                cfg['analyze_subjects'] = ['slo-general','throughput','kernel-time-share','batch']
                (root/'presets'/f'{trace}_{run}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
