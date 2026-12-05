"""Query the simulator's KV report at representative live sequence lengths."""
import csv
import json
import subprocess
from pathlib import Path
import yaml
D=Path(__file__).resolve().parent
S=D/'runtime'
rows=[]
for layout in ['tp8','dp8','owner_g8','owner_g4']:
    run=D/'runs/v31'/f'{layout}_{"fit" if layout=="dp8" else "full"}_k8_c1/raw'
    cfg=yaml.safe_load((run/'run_config.yaml').read_text())
    for length in [65536,131072,262144,524288,1048576]:
        cfg['pools']['main']['groups'][0]['arch']['max_model_len']=length
        tmp=D/'capacity_config.yaml'
        tmp.write_text(yaml.safe_dump(cfg))
        pools=json.loads(subprocess.check_output([str(S/'target/release/simulator'),'kv-cache',str(tmp),'--json'],cwd=S))['pools']
        live=json.loads((run/'kv_cache.json').read_text())['pools']
        a=pools[0]
        ts=live[0]['tiers']['tiers']
        n=len(pools)
        rows.append(dict(layout=layout,seq_len=length,pools=n,hbm_GB_gpu=a['accounting']['budget_bytes']/a['attention_shards']/1e9,hbm_tokens_pool=a['result']['capacity_tokens'],
            hbm_target_only_limit=sum(int(p['result']['max_concurrency_at_max_model_len']) for p in pools),
            target_bytes_gpu=a['result']['per_gpu_bytes_at_max_model_len'],dram_GB_gpu=ts[0]['capacity_gb'],ssd_GB_gpu=ts[1]['capacity_gb'],
            dram_retained_node=sum(p['tiers']['tiers'][0]['capacity_units']//length for p in live),ssd_retained_node=sum(p['tiers']['tiers'][1]['capacity_units']//length for p in live),
            hbm_active_node=min(sum(int(p['result']['max_concurrency_at_max_model_len']) for p in pools),64),dram_active_extra=0,ssd_active_extra=0))
with (D/'capacity.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
