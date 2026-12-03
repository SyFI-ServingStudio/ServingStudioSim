"""Prefill marginal per component for CP-CP/TP2 runs (same twin method as 13_prefill_cost/a2_split.py).
Decode-only model y = a + b*sum(dq) + g*sum(dkv) per component, fit on the pure-decode rows of all four
CP-CP runs (decode path identical: DP-TP2), evaluated at each mixed row's decode load.
Prefill marginal = (actual - twin) / prefill tokens. work = no lockstep idle; idle = marg - work.
PD P and DP-DP numbers from 13_prefill_cost/a2_split.json (same window, same method)."""
import json, numpy as np
from common_cp import COMPS
D13 = '/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/'
a2 = json.load(open(D13 + 'a2_split.json'))
NR = 8
runs = ['c1024_mbt8192', 'c512_mbt8192', 'c1024_mbt4096', 'c512_mbt4096']
Z = {r: np.load(f'cp_{r}.npz') for r in runs}
feats = lambda z, m: np.stack([np.ones(m.sum()), z['G_decode_query_rows'][m].sum(1), z['G_decode_kv_total'][m].sum(1) / 1e6], 1)
wkf = lambda CW: CW[:, :NR, :].sum(1) + NR * CW[:, NR, :]
def kkey(b):
    p = b.split('.', 1)
    return p[1] if len(p) > 1 and p[0] in ('first_kda_dense', 'kda_dense', 'dsa_moe_after_dense', 'dsa_moe', 'kda_moe') else b
allk = sorted({kkey(b) for r in runs for b in Z[r]['bases']})
def kmat(z, m):
    kb = np.array([kkey(b) for b in z['bases']]); Y = np.zeros((m.sum(), len(allk)))
    for j, k in enumerate(allk):
        s = kb == k
        if s.any(): Y[:, j] = z['BW'][m][:, s].sum(1)
    return Y
X = np.concatenate([feats(Z[r], Z[r]['pure']) for r in runs])
Yf = np.concatenate([NR * Z[r]['FM'][Z[r]['pure']] for r in runs])
Yw = np.concatenate([wkf(Z[r]['CW'][Z[r]['pure']]) for r in runs])
Yk = np.concatenate([kmat(Z[r], Z[r]['pure']) for r in runs])
cf, cw, ck = (np.linalg.lstsq(X, Y, rcond=None)[0] for Y in (Yf, Yw, Yk))
res = Yf.sum(1) - (X @ cf).sum(1)
print(f'decode model: {len(X)} pure rows, resid rms {np.sqrt((res**2).mean()):.2f} GPU-ms of mean {Yf.sum(1).mean():.1f}')
pdc = a2['pd_comp']; pdk = a2['pd_kernel']
out = {}
for r in runs:
    z = Z[r]; m = ~z['pure']; Xm = feats(z, m); ptok = z['G_prefill_tokens'][m].sum(); n = m.sum()
    act = NR * z['FM'][m]; pred = Xm @ cf; wk = wkf(z['CW'][m]); pw = Xm @ cw
    # decode load range check (twin extrapolation)
    dq = z['G_decode_query_rows'][m].sum(1); dqp = X[:, 1]
    rows = {}
    for k, c in enumerate(COMPS):
        mg = (act[:, k].sum() - pred[:, k].sum()) / ptok * 1e3; mw = (wk[:, k].sum() - pw[:, k].sum()) / ptok * 1e3
        rows[c] = dict(act=act[:, k].mean(), twin=pred[:, k].mean(), marg=mg, work=mw, idle=mg - mw, pd=pdc.get(c, 0.0))
    tot = sum(v['marg'] for v in rows.values())
    print(f'\n=== CP-CP/TP2 {r}: mixed rows {n} ({n/len(m):.0%}), prefill tok/iter {ptok/n:.0f}, iter {z["T"][m].mean():.1f} ms, '
          f'GPU-ms/iter actual {act.sum(1).mean():.1f} twin {pred.sum(1).mean():.1f}; decode rows/iter mixed {dq.mean():.0f} '
          f'(fit range {dqp.min():.0f}-{dqp.max():.0f}); prefill marginal {tot:.2f} GPU-s/1M (PD P {a2["pd_total"]:.2f})')
    print(f'   {"comp":12s} {"marg":>7s} {"work":>7s} {"idle":>7s} {"PD":>7s} {"diff":>7s}')
    for c in COMPS:
        v = rows[c]
        if abs(v['marg']) + abs(v['pd']) < 1e-3: continue
        print(f'   {c:12s} {v["marg"]:7.2f} {v["work"]:7.2f} {v["idle"]:7.2f} {v["pd"]:7.2f} {v["marg"]-v["pd"]:7.2f}')
    s = {k: sum(v[k] for v in rows.values()) for k in ('marg', 'work', 'idle', 'pd')}
    print(f'   {"SUM":12s} {s["marg"]:7.2f} {s["work"]:7.2f} {s["idle"]:7.2f} {s["pd"]:7.2f} {s["marg"]-s["pd"]:7.2f}')
    Ym = kmat(z, m); kr = {}
    for j, k in enumerate(allk):
        kr[k] = dict(marg=(Ym[:, j].sum() - (Xm @ ck[:, j]).sum()) / ptok * 1e3, pd=pdk.get(k, 0.0))
    print('   top kernels |CP marg - PD| (work GPU-s/1M prefill tok):')
    for k, v in sorted(kr.items(), key=lambda kv: -abs(kv[1]['marg'] - kv[1]['pd']))[:22]:
        print(f'     {k:52s} CP {v["marg"]:7.2f}  PD {v["pd"]:7.2f}  diff {v["marg"]-v["pd"]:7.2f}')
    out[r] = dict(comp=rows, kernel=kr, ptok_iter=ptok / n, total=tot)
json.dump(out, open('split_cp.json', 'w'), indent=1, default=float)
