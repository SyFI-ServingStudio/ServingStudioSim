"""Per-row extraction for CP-CP/TP2 runs -> npz (window 1-3.5 h). Same outputs as 13_prefill_cost/extract_colo.py."""
import sys, numpy as np
from common_cp import RUNS, load, COMPS, comp, base, fold, rank_matrix
run = sys.argv[1]
d = load(RUNS[run] / 'raw', 'main_0')
S = d['M']['slot_time_ms']; P = d['P']; names = d['names']
full = fold(P, S)
print(run, 'rows', len(full), 'fold vs logged max rel err', float(np.max(np.abs(full - d['total']) / d['total'])))
c = np.array([comp(n) for n in names]); b = np.array([base(n) for n in names])
FM = np.zeros((len(full), len(COMPS)))
for k, cc in enumerate(COMPS):
    m = c == cc
    if m.any():
        Z = S.copy(); Z[:, m] = 0; FM[:, k] = full - fold(P, Z)
Wk = S * d['mult'][None, :].astype(np.float32)
nr = d['nranks']; RM = rank_matrix(d['rank'], nr)
ci = np.array([COMPS.index(x) for x in c])
oh = np.zeros((len(c), (nr + 1) * len(COMPS)), np.float32)
for j in range(nr + 1): oh[np.arange(len(c)), j * len(COMPS) + ci] = RM[:, j]
CW = (Wk @ oh).reshape(len(full), nr + 1, len(COMPS))
bases = sorted(set(b)); bi = np.array([bases.index(x) for x in b])
gpu_w = RM[:, :nr].sum(1) + nr * RM[:, nr]
ohb = np.zeros((len(c), len(bases)), np.float32); ohb[np.arange(len(c)), bi] = gpu_w
BW = Wk @ ohb
G = d['G']; pure = G['prefill_tokens'].sum(1) == 0
np.savez_compressed(f'cp_{run}.npz', T=d['total'], Tf=full, FM=FM, CW=CW, BW=BW, bases=np.array(bases),
                    pure=pure, wall=d['wall'], **{'G_' + k: v for k, v in G.items()})
print('saved; pure-decode rows', int(pure.sum()), 'comp of unmatched-looking bases:',
      sorted({x for x, cc in zip(b, c) if cc == 'mHC_norm_other'})[:60])
