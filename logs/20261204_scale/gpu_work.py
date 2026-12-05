"""EP8 replay and EP16–64 compute proxies. Preserve the original per-source row count."""
import json
from pathlib import Path
D = Path(__file__).resolve().parent
X = D.parents[2] / 'm4-explore/x-megamoe'
src = json.loads((X / 'work/b200.json').read_text())
units = src['units']
selected = {1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192}
specs = []
for ep in (8,16,32,64):
    for s in units[0]['specs']:
        if ep != 8 and s['num_tokens'] not in selected:
            continue
        # Fold the sorted slot counts within each rank modulo the local
        # proxy expert count. The rank totals and summed top-k volume survive.
        local = 384 // ep
        old = s['per_slot_rows']
        rows = [sum(old[r*48+j:(r+1)*48:local]) for r in range(8) for j in range(local)]
        assert sum(rows) == 32*s['num_tokens'] and max(rows) <= 8*s['num_tokens']
        specs.append(dict(s,num_experts=8*local,per_slot_rows=rows))
units[0]['specs'] = specs
(D/'gpu_work.json').write_text(json.dumps(src))
print(len(specs))
