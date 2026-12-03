"""PD P pool (16 stage workers, 1 GPU each, stride-16 cost log) per-component and per-base GPU-ms, window 1-3.5 h,
plus per-base flops/bytes and the token / context features of each row."""
import numpy as np, json
from common import PD, load, comp, COMPS, fold_marginals, base
out = {}
for i in range(16):
    w = f'prefill_{i}'
    d = load(PD / 'raw', w, cols=('slot_time_ms', 'slot_flops', 'slot_bytes'))
    S = d['M']['slot_time_ms']
    full, fm = fold_marginals(d, S, COMPS, comp)
    err = float(np.max(np.abs(full - d['total']) / np.maximum(d['total'], 1e-9)))
    m = d['mult'][None, :]
    b = [base(n) for n in d['names']]
    BW = {}; BF = {}; BB = {}
    for j, x in enumerate(b):
        BW[x] = BW.get(x, 0) + float((S[:, j] * m[0, j]).sum())
        BF[x] = BF.get(x, 0) + float((d['M']['slot_flops'][:, j] * m[0, j]).sum())
        BB[x] = BB.get(x, 0) + float((d['M']['slot_bytes'][:, j] * m[0, j]).sum())
    G = d['G']
    out[w] = dict(rows=len(full), err=err, T=float(d['total'].sum()), FM={k: float(v.sum()) for k, v in fm.items()},
                  BW=BW, BF=BF, BB=BB, ptok=float(G['prefill_tokens'].sum()), bt=float(G['batch_tokens'].sum()),
                  ctx=float(G['ctx_tok'].sum()), nseg=float(G['nseg'].sum()), prefix=float(G['prefix_sum'].sum()),
                  bt_hist=np.histogram(G['batch_tokens'][:, 0], bins=[0, 1024, 2048, 4096, 8192, 16384, 32769])[0].tolist())
    print(w, out[w]['rows'], 'err', err, 'T', out[w]['T'], 'ptok', out[w]['ptok'], flush=True)
json.dump(out, open('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/pd_p.json', 'w'))
