"""Archive the independent cold-B200 reference at the exact attention workload shapes."""
import csv
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parents[3]/'wt-m4-attn/tools/msa2-attn/profile/h16-prefill'
def key(r):return tuple(r[k] for k in ('regime','deployment','rows','end_context'))
floors={key(r):r for r in csv.DictReader((P/'workload-floors.csv').open())}
rows=[]
for r in csv.DictReader((P/'workload-floor-comparison.csv').open()):
    f=floors[key(r)]
    rows.append({**r,**{k:f[k] for k in ['compulsory_read_bytes','output_bytes','valid_tokens','unique_tokens','resident_fp8_compute_ref_us','exp_throughput_ref_us']}})
with (D/'attention_measured_floors.csv').open('w') as out:
    w=csv.DictWriter(out,lineterminator="\n",fieldnames=rows[0]);w.writeheader();w.writerows(rows)
