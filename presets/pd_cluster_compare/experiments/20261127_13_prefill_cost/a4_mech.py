"""Mechanisms on colo mixed rows.
(A) cross-check: within-run OLS of per-iteration GPU-ms (8 x fold marginal) on
    [1, sum dq, sum dkv, sum ptok, sum ctx_tok, sum nseg]; prefill part = ptok, ctx, nseg terms.
(B) padding to the busiest rank: MoE-path slots run at pad16(max_r batch_tokens) rows on every rank.
(C) lockstep idle of rank-local components (fold - work) and per-rank spread of prefill tokens / context.
"""
import numpy as np
from common import COMPS
D = '/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/'
NR = 8
pad16 = lambda x: np.ceil(x / 16) * 16
for run in ['c1024_mbt1024', 'c1024_mbt2048', 'c1024_mbt8192']:
    z = np.load(D + f'colo_{run}.npz'); m = ~z['pure']
    g = {k[2:]: z[k][m] for k in z.files if k.startswith('G_')}
    FM = NR * z['FM'][m]; CW = z['CW'][m]; wk = CW[:, :NR, :].sum(1) + NR * CW[:, NR, :]
    ptok = g['prefill_tokens'].sum()
    X = np.stack([np.ones(m.sum()), g['decode_query_rows'].sum(1), g['decode_kv_total'].sum(1) / 1e6,
                  g['prefill_tokens'].sum(1), g['ctx_tok'].sum(1) / 1e6, g['nseg'].sum(1)], 1)
    cf = np.linalg.lstsq(X, FM, rcond=None)[0]
    pre = X[:, 3:] @ cf[3:]
    r2 = 1 - ((FM.sum(1) - X @ cf.sum(1)) ** 2).sum() / ((FM.sum(1) - FM.sum(1).mean()) ** 2).sum()
    print(f'\n=== {run}  rows {m.sum()}  (A) within-run OLS, R2(total) {r2:.3f}: prefill marginal {pre.sum()/ptok*1e3:.2f} GPU-s/1M; '
          f'coef total: per prefill tok {cf[3].sum()*1e3:.1f} GPU-us, per 1M ctx tok {cf[4].sum():.2f} GPU-ms, per seg {cf[5].sum():.3f} GPU-ms, per decode row {cf[1].sum()*1e3:.1f} GPU-us')
    print('    ' + ' '.join(f'{c}:{pre[:, k].sum()/ptok*1e3:.2f}' for k, c in enumerate(COMPS)))
    # (B) padding
    bt = g['batch_tokens']; P = pad16(bt.max(1)) * NR; S = bt.sum(1)
    dq = g['decode_query_rows']; Pd = pad16(dq.max(1)) * NR
    print(f'  (B) padded rows/iter {P.mean():.0f} vs real {S.mean():.0f} (pad factor {P.mean()/S.mean():.3f}); decode twin padded {Pd.mean():.0f} vs {dq.sum(1).mean():.0f};'
          f' prefill-induced padded rows {(P-Pd).mean():.0f} for {g["prefill_tokens"].sum(1).mean():.0f} prefill tok')
    for c in ['MoE_comm', 'MoE_routed', 'MoE_shared', 'MoE_router', 'DenseFFN', 'mHC_norm_other']:
        k = COMPS.index(c)
        A = np.stack([np.ones(m.sum()), P], 1); b = np.linalg.lstsq(A, wk[:, k], rcond=None)[0]
        resid = wk[:, k] - A @ b
        waste = b[1] * (P - S)  # GPU-ms per iter spent on padding rows
        print(f'     {c:14s} work = {b[0]:6.2f} + {b[1]*1e3:7.3f} GPU-us x padded row (rms {np.sqrt((resid**2).mean()):.2f}); padding waste {waste.mean():6.2f} GPU-ms/iter = {waste.sum()/ptok*1e3:5.2f} GPU-s/1M prefill;'
              f' per real token {b[1]*1e3*P.mean()/S.mean():.3f} GPU-us')
    # (C) lockstep idle + spread
    pt = g['prefill_tokens']; cx = g['ctx_tok']
    print(f'  (C) per-rank prefill tok: mean {pt.mean():.0f}, mean(max_r) {pt.max(1).mean():.0f}, mean(min_r) {pt.min(1).mean():.0f}, max/mean {pt.max(1).mean()/pt.mean():.2f};'
          f' ranks with prefill {(pt>0).sum(1).mean():.2f}/8; per-rank ctx tok (M): mean {cx.mean()/1e6:.1f}, mean(max_r) {cx.max(1).mean()/1e6:.1f}, max/mean {cx.max(1).mean()/cx.mean():.2f};'
          f' batch tok max/mean {bt.max(1).mean()/bt.mean():.3f}')
    for c in ['DSA_attn', 'KDA', 'DFlash2', 'lm_head', 'MoE_routed']:
        k = COMPS.index(c)
        r = CW[:, :NR, k]
        print(f'     {c:10s} fold {FM[:,k].mean():7.2f}  rank-work {wk[:,k].mean():7.2f}  lockstep idle {FM[:,k].mean()-wk[:,k].mean():6.2f} GPU-ms/iter'
              f' ({(FM[:,k].sum()-wk[:,k].sum())/ptok*1e3:.2f} GPU-s/1M prefill tok); rank max/mean {r.max(1).mean()/r.mean():.3f}; corr(rank work, rank ptok) {np.corrcoef(r.ravel(), pt.ravel())[0,1]:.2f}, corr(rank work, rank ctx) {np.corrcoef(r.ravel(), cx.ravel())[0,1]:.2f}')
    tot_idle = FM.sum(1) - wk.sum(1)
    print(f'     total fold-work (idle/overlap) {tot_idle.mean():.2f} GPU-ms/iter = {tot_idle.sum()/ptok*1e3:.2f} GPU-s/1M prefill tok')
