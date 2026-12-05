"""Read each layout from simulator kv-cache. Per-rank model weights come from Rust."""
import csv,json,subprocess,tempfile
from pathlib import Path
import yaml
from prepare import D,R,TPL,budget,weights,WINDOW_BYTES,make,S
rows=[]
for old in csv.DictReader((S/'capacity.csv').open()):
    seq=int(old['seq_len'])
    if seq not in (131072,262144,524288,1048576):continue
    l=old['layout'];tp=TPL[l];wt,wd=weights(tp,8)
    groups=8//tp
    slots=64//groups
    rows.append(dict(layout=l,ep=8,tp=tp,seq_len=seq,status='EP8_SIM',pools=int(old['pools']),
        target_weight_GB=wt/1e9,draft_weight_GB=wd/1e9,weights_GB=(wt+wd)/1e9,
        target_KV_GB=float(old['hbm_GB_gpu']),draft_GB=64*WINDOW_BYTES/8/1e9,draft_slots_per_projection_group=slots,
        target_tokens_per_pool=int(old['hbm_tokens_pool']),target_bytes_per_request_per_gpu=float(old['target_bytes_gpu']),
        target_active=int(old['hbm_target_only_limit']),active_with_draft=int(old['hbm_active_node']),
        dram_GB_gpu=150,ssd_GB_gpu=2000,host_active_extra=0))
for ep in [16,32,64]:
    for l,tp in TPL.items():
        _,preset=make('agentx',l,ep,8,1,'capacity_probe',100)
        cfg=yaml.safe_load(preset.read_text())
        gb,slots=budget(l,ep)
        wt,wd=weights(tp,ep)
        for seq in [131072,262144,524288,1048576]:
            cfg['pools']['main']['groups'][0]['arch']['max_model_len']=seq
            with tempfile.NamedTemporaryFile(suffix='.yaml',mode='w') as f:
                f.write(yaml.safe_dump(cfg));f.flush()
                ps=json.loads(subprocess.check_output([R/'target/release/simulator','kv-cache',f.name,'--json'],cwd=R))['pools']
            p=ps[0]; pools=len(ps)
            assert pools*p['attention_shards']==ep
            actual=p['accounting']['budget_bytes']/1e9/p['attention_shards']
            assert abs(actual-gb)<1e-6
            n=sum(int(i['result']['max_concurrency_at_max_model_len']) for i in ps)
            rows.append(dict(layout=l,ep=ep,tp=tp,seq_len=seq,status='ESTIMATED',pools=pools,
                target_weight_GB=wt/1e9,draft_weight_GB=wd/1e9,weights_GB=(wt+wd)/1e9,
                target_KV_GB=actual,draft_GB=slots*WINDOW_BYTES/tp/1e9,draft_slots_per_projection_group=slots,
                target_tokens_per_pool=p['result']['capacity_tokens'],target_bytes_per_request_per_gpu=p['result']['per_gpu_bytes_at_max_model_len'],
                target_active=n,active_with_draft=min(n,slots*(ep//tp)),dram_GB_gpu=150,ssd_GB_gpu=2000,host_active_extra=0))
with (D/'capacity.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
