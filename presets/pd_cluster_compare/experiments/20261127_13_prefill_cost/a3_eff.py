"""Achieved efficiency per kernel key (sum flops / sum time, sum bytes / sum time) on mixed rows of colo runs
(every 8th row group) vs PD P pool (all stride rows). Leaf multiplicity applied to time, flops and bytes."""
import json, sys, numpy as np
from common import RUNS, load, base
def kkey(b):
    p = b.split('.', 1)
    return p[1] if len(p) > 1 and p[0] in ('first_kda_dense', 'kda_dense', 'dsa_moe_after_dense', 'dsa_moe', 'kda_moe') else b
D = '/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/'
pd = json.load(open(D + 'pd_p.json'))
agg = {}
for v in pd.values():
    for b in v['BW']:
        k = kkey(b); a = agg.setdefault(k, [0, 0, 0])
        a[0] += v['BW'][b]; a[1] += v['BF'][b]; a[2] += v['BB'][b]
out = {'PD': agg}
for run in sys.argv[1:]:
    d = load(RUNS[run] / 'raw', 'main_0', cols=('slot_time_ms', 'slot_flops', 'slot_bytes'), rowgroup_stride=8)
    m = d['G']['prefill_tokens'].sum(1) > 0
    mult = d['mult'].astype(np.float32)
    T = (d['M']['slot_time_ms'][m] * mult).sum(0); F = (d['M']['slot_flops'][m].astype(np.float64) * mult).sum(0)
    B = (d['M']['slot_bytes'][m].astype(np.float64) * mult).sum(0)
    a = {}
    for j, n in enumerate(d['names']):
        k = kkey(base(n)); x = a.setdefault(k, [0, 0, 0]); x[0] += float(T[j]); x[1] += float(F[j]); x[2] += float(B[j])
    out[run] = a
    print(run, 'rows', int(m.sum()))
json.dump(out, open(D + 'a3_eff.json', 'w'))
