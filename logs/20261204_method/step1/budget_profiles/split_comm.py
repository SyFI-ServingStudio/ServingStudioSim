"""MNNVL allocates one fixed hidden width and subgroup per profiler unit."""
import json
from collections import defaultdict
from pathlib import Path
d=Path(__file__).resolve().parent;out=d/'comm_groups';out.mkdir(exist_ok=True)
sub=defaultdict(list)
for u in json.loads((d/'multi_comm.json').read_text())['units']:
    by=defaultdict(list)
    for x in u['specs']:by[(x['num_gpus'],x['hidden_size'],x.get('top_k',1))].append(x)
    for k,specs in by.items():sub[k].append({**u,'specs':specs})
for k,units in sub.items():
    (out/('_'.join(map(str,k))+'.json')).write_text(json.dumps(dict(schema_version=1,units=units)))
