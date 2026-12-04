"""Prefill marginal per component (colo) vs PD P pool.

Colo method (counterfactual decode-only twin): for each component c, GPU-ms/iter = 8 x fold-marginal (sums to 8T).
A decode-only model  y_c = a + b*sum_r(dq_r) + g*sum_r(dkv_r)  is fit on the pure-decode iterations of the same
deployment (c512_mbt1024: 43 rows at 226 dq/rank, c1024_mbt8192: 70 logged rows at 679 dq/rank) and evaluated at
each mixed iteration's own decode load. Prefill marginal = actual - predicted, summed, / prefill tokens.
Work (no lockstep idle) is split the same way; (fold - work) = lockstep idle / overlap.
Per kernel (base slot name without layer type), the same decode model is fit on GPU-ms work.
P pool: sum over 16 stage workers of fold marginals (1 GPU each, all prefill) / prefill tokens (last stages).
"""
import json, numpy as np
from common import COMPS
D = '/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/'
Z = {r: np.load(D + f'colo_{r}.npz') for r in ['c1024_mbt1024', 'c512_mbt1024', 'c1024_mbt2048', 'c1024_mbt8192']}
NR = 8


def feats(z, m):
    return np.stack([np.ones(m.sum()), z['G_decode_query_rows'][m].sum(1), z['G_decode_kv_total'][m].sum(1) / 1e6], 1)


def kkey(b):  # kernel key: drop layer-type prefix
    p = b.split('.', 1)
    return p[1] if len(p) > 1 and p[0] in ('first_kda_dense', 'kda_dense', 'dsa_moe_after_dense', 'dsa_moe', 'kda_moe') else b


# pure-decode training set
Xp, Yfm, Ywk, Ybase = [], [], [], {}
allkeys = sorted(set(kkey(b) for r in Z for b in Z[r]['bases']))
for r in ['c512_mbt1024', 'c1024_mbt8192']:
    z = Z[r]; m = z['pure']
    Xp.append(feats(z, m)); Yfm.append(NR * z['FM'][m])
    CW = z['CW'][m]; Ywk.append(CW[:, :NR, :].sum(1) + NR * CW[:, NR, :])
    kb = np.array([kkey(b) for b in z['bases']])
    Yb = np.zeros((m.sum(), len(allkeys)))
    for j, k in enumerate(allkeys):
        sel = kb == k
        if sel.any(): Yb[:, j] = z['BW'][m][:, sel].sum(1)
    Ybase.setdefault('Y', []).append(Yb)
Xp = np.concatenate(Xp); Yfm = np.concatenate(Yfm); Ywk = np.concatenate(Ywk); Yb = np.concatenate(Ybase['Y'])
cf_fm = np.linalg.lstsq(Xp, Yfm, rcond=None)[0]; cf_wk = np.linalg.lstsq(Xp, Ywk, rcond=None)[0]
cf_b = np.linalg.lstsq(Xp, Yb, rcond=None)[0]
res = Yfm.sum(1) - (Xp @ cf_fm).sum(1)
print(f'decode model on {len(Xp)} pure rows: total GPU-ms resid rms {np.sqrt((res**2).mean()):.2f}, mean {Yfm.sum(1).mean():.1f};'
      f' coef total: a {cf_fm[0].sum():.1f} GPU-ms, b {cf_fm[1].sum()*1e3:.2f} GPU-us/decode row, g {cf_fm[2].sum():.2f} GPU-ms/1M kv')

# PD P pool
pd = json.load(open(D + 'pd_p.json'))
pd_ptok = sum(pd[f'prefill_{i}']['ptok'] for i in (3, 7, 11, 15))
pd_T = sum(v['T'] for v in pd.values())
pd_c = {c: sum(v['FM'].get(c, 0) for v in pd.values()) / pd_ptok * 1e3 for c in COMPS}
pd_k = {}
for v in pd.values():
    for b, x in v['BW'].items(): pd_k[kkey(b)] = pd_k.get(kkey(b), 0) + x / pd_ptok * 1e3
pd_kf = {}; pd_kb = {}
for v in pd.values():
    for b, x in v['BF'].items(): pd_kf[kkey(b)] = pd_kf.get(kkey(b), 0) + x
    for b, x in v['BB'].items(): pd_kb[kkey(b)] = pd_kb.get(kkey(b), 0) + x
print(f'PD P pool: total {pd_T/pd_ptok*1e3:.2f} GPU-s/1M prefill tok (stride-16 rows; report 26.3)')

out = {'pd_comp': pd_c, 'pd_kernel': pd_k, 'pd_total': pd_T / pd_ptok * 1e3}
for r in ['c1024_mbt1024', 'c1024_mbt2048', 'c1024_mbt8192', 'c512_mbt1024']:
    z = Z[r]; m = ~z['pure']
    X = feats(z, m); ptok = z['G_prefill_tokens'][m].sum()
    act = NR * z['FM'][m]; pred = X @ cf_fm
    CW = z['CW'][m]; wk = CW[:, :NR, :].sum(1) + NR * CW[:, NR, :]; predw = X @ cf_wk
    tot_act = act.sum() / ptok * 1e3; tot_pred = pred.sum() / ptok * 1e3
    print(f'\n== {r}: mixed rows {m.sum()}, prefill tok/iter {ptok/m.sum():.0f}, GPU-ms/iter actual {act.sum(1).mean():.1f}, '
          f'decode-only twin {pred.sum(1).mean():.1f} -> prefill marginal {(act.sum()-pred.sum())/ptok*1e3:.2f} GPU-s/1M prefill tok (PD P {pd_T/pd_ptok*1e3:.2f})')
    print(f'   {"comp":14s} {"act/iter":>8s} {"twin/iter":>9s} {"marg/1M":>8s} {"PD P/1M":>8s} {"diff":>7s} | {"work marg/1M":>12s} {"idle marg/1M":>12s}')
    rows = {}
    for k, c in enumerate(COMPS):
        mg = (act[:, k].sum() - pred[:, k].sum()) / ptok * 1e3
        mw = (wk[:, k].sum() - predw[:, k].sum()) / ptok * 1e3
        rows[c] = dict(act=act[:, k].mean(), twin=pred[:, k].mean(), marg=mg, pd=pd_c[c], work=mw, idle=mg - mw)
        print(f'   {c:14s} {act[:,k].mean():8.2f} {pred[:,k].mean():9.2f} {mg:8.2f} {pd_c[c]:8.2f} {mg-pd_c[c]:7.2f} | {mw:12.2f} {mg-mw:12.2f}')
    s = {k: sum(v[k] for v in rows.values()) for k in ['marg', 'pd', 'work', 'idle']}
    print(f'   {"SUM":14s} {"":8s} {"":9s} {s["marg"]:8.2f} {s["pd"]:8.2f} {s["marg"]-s["pd"]:7.2f} | {s["work"]:12.2f} {s["idle"]:12.2f}')
    # kernels
    kb = np.array([kkey(b) for b in z['bases']])
    BW = z['BW'][m]
    kr = {}
    for j, k in enumerate(allkeys):
        sel = kb == k
        a = BW[:, sel].sum() if sel.any() else 0.0
        p = (X @ cf_b[:, j]).sum()
        kr[k] = dict(act=a / m.sum(), marg=(a - p) / ptok * 1e3, pd=pd_k.get(k, 0.0))
    out[r] = dict(comp=rows, kernel=kr, ptok_iter=ptok / m.sum())
    top = sorted(kr.items(), key=lambda kv: -abs(kv[1]['marg'] - kv[1]['pd']))[:40]
    print(f'   top kernels by |colo marg - PD|  (GPU-s/1M prefill tok; work, no idle)')
    for k, v in top:
        print(f'     {k:55s} colo {v["marg"]:7.2f}  PD {v["pd"]:7.2f}  diff {v["marg"]-v["pd"]:7.2f}   colo act/iter {v["act"]:.2f} GPU-ms')
json.dump(out, open(D + 'a2_split.json', 'w'), indent=1, default=float)
