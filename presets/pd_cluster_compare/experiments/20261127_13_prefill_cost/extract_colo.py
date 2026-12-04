"""Per-row extraction for colo runs -> npz (window 1-3.5 h).

Saves per row: T (logged + refolded), per-component fold marginal (ms wall), per-component per-rank work
(ms, slot*multiplicity; rank -1 = collective leaves), per-base-slot work summed over ranks (GPU-ms, collectives x8),
per-base per-rank work for pure-decode rows, group features.
"""
import sys, numpy as np
from common import RUNS, load, comp_arrays, fold_marginals, COMPS, comp, fold
run = sys.argv[1]
d = load(RUNS[run] / 'raw', 'main_0')
S = d['M']['slot_time_ms']
c, b = comp_arrays(d)
full, fm = fold_marginals(d, S, COMPS, comp)
print(run, 'rows', len(full), 'fold vs logged max rel err', float(np.max(np.abs(full - d['total']) / d['total'])))
Wk = S * d['mult'][None, :].astype(np.float32)
nr = d['nranks']; rank = d['rank']
ci = np.array([COMPS.index(x) for x in c])
# per-rank comp work: rows x (nr+1) x comps  (last = collective)
R = np.where(rank < 0, nr, rank)
oh = np.zeros((len(c), (nr + 1) * len(COMPS)), np.float32); oh[np.arange(len(c)), R * len(COMPS) + ci] = 1
CW = (Wk @ oh).reshape(len(full), nr + 1, len(COMPS))
bases = sorted(set(b)); bi = np.array([bases.index(x) for x in b])
gpu_w = np.where(rank < 0, nr, 1).astype(np.float32)  # collective leaf costs every GPU
ohb = np.zeros((len(c), len(bases)), np.float32); ohb[np.arange(len(c)), bi] = gpu_w
BW = Wk @ ohb  # GPU-ms per base, summed over ranks
G = d['G']
pure = (G['prefill_tokens'].sum(1) == 0)
ohr = np.zeros((len(c), (nr + 1) * len(bases)), np.float32); ohr[np.arange(len(c)), R * len(bases) + bi] = 1
BWR_pure = (Wk[pure] @ ohr).reshape(pure.sum(), nr + 1, len(bases))
np.savez_compressed(f'/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/colo_{run}.npz',
                    T=d['total'], Tf=full, FM=np.stack([fm[k] for k in COMPS], 1), CW=CW, BW=BW, bases=np.array(bases),
                    base_comp=np.array([comp('x.' + x) for x in bases]), pure=pure, BWR_pure=BWR_pure,
                    wall=d['wall'], **{'G_' + k: v for k, v in G.items()})
print('saved; pure-decode rows', int(pure.sum()))
