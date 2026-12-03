"""Shared loaders for the colo-vs-PD prefill cost study (analysis only, CPU).

Tree fold = extract_dsa.fold (CostTree::aggregate replay). Each leaf gets a DP/EP rank index from the
8-way `Max over ... ranks` node it sits under (child order == cost_log `groups` order, checked via
lm_head m = decode rows + finishing prefill segments) or -1 for leaves outside any rank Max (collectives,
which every GPU waits on). Leaf multiplicity = product of Scale factors above it.
"""
import json, sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

sys.path.insert(0, '/raid/kanzhu/ServingStudio/wt-pd-cluster-dsacp/logs/20261126_33_dsa_study')
from extract_dsa import parse_nodes, fold  # noqa: E402

W = (3.6e6, 12.6e6)  # 1 h .. 3.5 h

COLO = Path('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_04_colo_curve/runs_r10')
RUNS = {
    'c1024_mbt1024': COLO / 'c1024_mbt1024',
    'c512_mbt1024': COLO / 'c512_mbt1024',
    'c1024_mbt2048': COLO / 'c1024_mbt2048',
    'c1024_mbt8192': Path('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_05_colo_r10/runs/dp8_c1024_mbt8192'),
}
PD = Path('/raid/kanzhu/ServingStudio/wt-pd-cluster-large/logs/20261126_19_large_scale/runs/pd_curve_dram/g36_pp4x4_ep4x5_c1024')


def base(name):
    """slot name without the 'unified.'/'pd.' prefix and with routed_rankN -> routed."""
    n = name.split('.', 1)[1] if '.' in name else name
    import re
    return re.sub(r'routed_rank\d+', 'routed', n)


def comp(name):
    n = base(name)
    if 'dsa_cp_' in n: return 'DSA_CP'
    if '.dsa.' in n or n.startswith('dsa.'):
        return 'DSA_attn'
    if 'kda' in n and ('.kda.' in n or n.startswith('kda_recoverssm')): return 'KDA'
    if '.moe.' in n:
        if 'fast_all_gather' in n or 'reduce_scatter' in n or 'dispatch' in n and 'quant' not in n or 'combine' in n:
            return 'MoE_comm'
        if 'fused_moe' in n: return 'MoE_routed'
        if 'shared_expert' in n: return 'MoE_shared'
        return 'MoE_router'
    if 'dense_ffn' in n: return 'DenseFFN'
    if n.startswith('dflash2'): return 'DFlash2'
    if 'lm_head' in n: return 'lm_head'
    return 'mHC_norm_other'


COMPS = ['DSA_attn', 'DSA_CP', 'KDA', 'MoE_routed', 'MoE_comm', 'MoE_router', 'MoE_shared', 'DenseFFN', 'DFlash2',
         'lm_head', 'mHC_norm_other']


def tree(raw, worker):
    sec = json.load(open(raw / 'cost_manifest' / f'worker_{worker}.json'))['sections'][0]
    names = [s['name'] for s in sec['slots']]
    P = parse_nodes(sec['nodes'])
    labels = sec['node_labels']
    n = len(names)
    rank = np.full(n, -1, int); mult = np.zeros(n)
    stack = [(0, 1.0, -1)]
    while stack:
        i, f, r = stack.pop()
        kind, extra, ch = P[i]
        if kind == 'Leaf':
            mult[extra] += f; rank[extra] = r; continue
        lab = labels[i] or ''
        cf = f * extra if kind == 'Scale' else f
        ch = list(ch)
        if kind == 'Max' and len(ch) == 8 and 'ranks' in lab.lower() or (kind == 'Max' and len(ch) == 8 and lab == '' ):
            for k, c in enumerate(ch): stack.append((c, cf, k))
        else:
            for c in ch: stack.append((c, cf, r))
    return names, P, rank, mult, labels


def groups_feats(gcol, nranks):
    """gcol: pyarrow ListArray of group structs. Returns dict of (rows, nranks) arrays."""
    flat = gcol.flatten()
    rows = len(gcol)
    out = {}
    for f in ['batch_tokens', 'prefill_tokens', 'decode_request_count', 'decode_kv_total', 'decode_query_rows']:
        out[f] = flat.field(f).to_numpy().astype(np.float64).reshape(rows, nranks)
    pre = flat.field('prefill_prefix_lens'); app = flat.field('prefill_append_lens')
    po = pre.offsets.to_numpy(); pv = pre.values.to_numpy().astype(np.float64); av = app.values.to_numpy().astype(np.float64)
    seg = np.repeat(np.arange(len(po) - 1), np.diff(po))
    G = rows * nranks
    out['nseg'] = np.bincount(seg, minlength=G).reshape(rows, nranks).astype(float)
    # attention context: sum over prefill segment tokens of their key count (prefix + causal half of append)
    out['ctx_tok'] = np.bincount(seg, weights=av * (pv + (av + 1) / 2), minlength=G).reshape(rows, nranks)
    out['prefix_sum'] = np.bincount(seg, weights=pv, minlength=G).reshape(rows, nranks)
    return out


def load(raw, worker, cols=('slot_time_ms',), window=W, rowgroup_stride=1):
    """Returns names, P, rank, mult, wall, total, groups feats, and dict of slot matrices (float32)."""
    names, P, rank, mult, labels = tree(raw, worker)
    pf = pq.ParquetFile(raw / 'cost_log' / f'worker_{worker}.parquet')
    nslot = len(names)
    rgs = list(range(0, pf.num_row_groups, rowgroup_stride))
    parts = {c: [] for c in cols}; walls = []; tots = []; gl = []
    for rg in rgs:
        t = pf.read_row_group(rg, columns=['wall_start_ms', 'total_time_ms', 'groups', *cols])
        w = t['wall_start_ms'].to_numpy()
        keep = np.where((w >= window[0]) & (w < window[1]))[0]
        if len(keep) == 0: continue
        t = t.take(pa.array(keep))
        walls.append(t['wall_start_ms'].to_numpy()); tots.append(t['total_time_ms'].to_numpy())
        gl.append(t['groups'].combine_chunks())
        for c in cols:
            parts[c].append(t[c].combine_chunks().flatten().to_numpy().reshape(-1, nslot).astype(np.float32))
    wall = np.concatenate(walls); total = np.concatenate(tots)
    garr = pa.concat_arrays(gl)
    nr = len(garr[0].as_py()) if len(garr) else 1
    G = groups_feats(garr, nr)
    M = {c: np.concatenate(parts[c]) for c in cols}
    return dict(names=names, P=P, rank=rank, mult=mult, labels=labels, wall=wall, total=total, G=G, M=M, nranks=nr)


def comp_arrays(d):
    names = d['names']
    c = np.array([comp(n) for n in names]); b = np.array([base(n) for n in names])
    return c, b


def fold_marginals(d, S=None, keys=None, keyfn=None):
    """Per-row wall-time marginal (ms) of each key group: fold(full) - fold(group zeroed)."""
    S = d['M']['slot_time_ms'] if S is None else S
    full = fold(d['P'], S)
    lab = np.array([keyfn(n) for n in d['names']])
    keys = keys or sorted(set(lab))
    out = {}
    for k in keys:
        m = lab == k
        if not m.any(): out[k] = np.zeros(len(full)); continue
        Z = S.copy(); Z[:, m] = 0
        out[k] = full - fold(d['P'], Z)
    return full, out


def work(d, S=None):
    """Per-row per-rank work by slot: S * mult (ms). Leaves with rank -1 (collectives) are charged to all ranks."""
    S = d['M']['slot_time_ms'] if S is None else S
    return S * d['mult'][None, :].astype(np.float32)
