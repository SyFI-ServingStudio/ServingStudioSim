"""Deduplicate the missing native endpoint specs and assign their actual GPU widths."""
import json
from collections import defaultdict
from pathlib import Path
d=Path(__file__).resolve().parent
groups=defaultdict(dict)
for p in sorted(d.glob('native_*_*.json')):
    for unit in json.loads(p.read_text())['units']:
        for s in unit['specs']:
            k=unit['kernel_kind']
            if k in ('row_all_gather','moe_ep_reduce_scatter'):lane='multi_comm'
            elif k=='mega_moe' and s['ep_size']==8:lane='multi_experts'
            elif k=='compress_state_prefill' and s['num_tokens']>16384:lane='single_extra'
            else:continue
            bag=groups[lane].setdefault((k,unit['backend'],unit['gpu_name']),{})
            bag[json.dumps(s,sort_keys=True)]=s
for lane,units in groups.items():
    work=[dict(kernel_kind=k,backend=b,gpu_name=g,specs=list(specs.values())) for (k,b,g),specs in units.items()]
    (d/(lane+'.json')).write_text(json.dumps(dict(schema_version=1,units=work)))
    print(lane,[(u['kernel_kind'],len(u['specs'])) for u in work])
