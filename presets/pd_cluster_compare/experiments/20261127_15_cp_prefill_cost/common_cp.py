"""CP-CP/TP2 variant of 13_prefill_cost/common.py (analysis only, CPU).

Differences: leaves under the 4-way 'KDA tensor-parallel over the group [Max over groups' node belong to
group g = ranks {2g, 2g+1} (code 8+g; each leaf is one TP rank's time, both ranks busy); KDA CP state
exchange/return and KDA TP all-gather/reduce-scatter get their own components.
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, '/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost')
import common as C  # noqa: E402
from common import parse_nodes, fold, base, groups_feats, W  # noqa: E402,F401

R = Path('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_12_cp_delayer/runs')
RUNS = {f'c{c}_mbt{m}': R / f'cpcp_c{c}_mbt{m}_delay_n4_pdFalse' for c in (512, 1024) for m in (4096, 8192)}

COMPS = ['DSA_attn', 'DSA_CP', 'KDA', 'KDA_CPx', 'KDA_TPcomm', 'MoE_routed', 'MoE_comm', 'MoE_router', 'MoE_shared',
         'DenseFFN', 'DFlash2', 'lm_head', 'mHC_norm_other']


def comp(name):
    n = base(name)
    if 'kda_cp_state' in n: return 'KDA_CPx'
    if 'attn_tp_input_all_gather' in n or 'attn_tp_output_reduce_scatter' in n: return 'KDA_TPcomm'
    return C.comp(name)


def tree(raw, worker):
    sec = json.load(open(raw / 'cost_manifest' / f'worker_{worker}.json'))['sections'][0]
    names = [s['name'] for s in sec['slots']]
    P = parse_nodes(sec['nodes']); labels = sec['node_labels']
    n = len(names); rank = np.full(n, -1, int); mult = np.zeros(n)
    stack = [(0, 1.0, -1)]
    while stack:
        i, f, r = stack.pop()
        kind, extra, ch = P[i]
        if kind == 'Leaf':
            mult[extra] += f
            assert rank[extra] in (-1, r) or mult[extra] == f, names[extra]
            rank[extra] = r; continue
        lab = labels[i] or ''
        cf = f * extra if kind == 'Scale' else f
        ch = list(ch)
        if kind == 'Max' and len(ch) == 8 and ('ranks' in lab.lower() or lab == ''):
            for k, c in enumerate(ch): stack.append((c, cf, k))
        elif kind == 'Max' and len(ch) == 4 and 'Max over groups' in lab:
            for k, c in enumerate(ch): stack.append((c, cf, 8 + k))
        else:
            for c in ch: stack.append((c, cf, r))
    return names, P, rank, mult, labels


C.tree = tree  # C.load uses it
load = C.load


def rank_matrix(rank, nr=8):
    """slots x (nr + 1): GPU share of each leaf on each rank; last column = collective (every GPU)."""
    M = np.zeros((len(rank), nr + 1), np.float32)
    for i, r in enumerate(rank):
        if r < 0: M[i, nr] = 1
        elif r < nr: M[i, r] = 1
        else: g = r - nr; M[i, 2 * g] = 1; M[i, 2 * g + 1] = 1
    return M
