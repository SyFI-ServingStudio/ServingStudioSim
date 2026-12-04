# Add req_s (completed requests per second, whole system, in the row's window) and per-request token composition
# (fresh / declared prefix / output, means over requests whose first token is in the window) to every results_*.jsonl row.
# Window: v31 [60, 210) min, agentx [15, 60) min (as the rows). Locates each row's run dir from its src.
import json, glob, os, sys, numpy as np, pyarrow.parquet as pq
ROOTS = ['/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/', '/raid/kanzhu/ServingStudio/old-wt/wt-pd-cluster-large/logs/',
         '/raid/kanzhu/ServingStudio/old-wt/wt-pd-cluster-colok2/logs/', '/raid/kanzhu/ServingStudio/old-wt/wt-pd-cluster-ranktok/logs/']
def find(src):
    src = src.split(' · ')[0].rstrip('/')
    a, b = src.split('/', 1) if '/' in src else (src, '')
    cands = []
    if a == 'phase_v31':
        cands = [r + d + '/runs/phase_v31/' + b for r in ROOTS for d in ('20261126_18_unified_kernels', '20261126_21_unified_conc')]
    for r in ROOTS:
        for sub in ('runs/', 'runs_lcp/', 'runs_dsa/', '', 'runs/agentx/'):
            cands.append(f'{r}{a}/{sub}{b}')
            if b.startswith('v31/'): cands.append(f'{r}{a}/{sub}v31c/' + b[4:])  # 20261128_5 colo MegaMoE runs live under runs/v31c
    for d in cands:
        if os.path.exists(d + '/raw/request_slo.parquet'): return d
    return None
def nn(a): return np.array([np.nan if v is None else v for v in a], float)
for f in (sys.argv[1:] or sorted(glob.glob('results_*.jsonl'))):
    rows = [json.loads(l) for l in open(f)]; miss = 0
    for r in rows:
        d = find(r['src'])
        if not d: miss += 1; continue
        lo, hi = (3.6e6, 12.6e6) if r['trace'] == 'v31' else (0.9e6, 3.6e6)
        t = pq.read_table(d + '/raw/request_slo.parquet', columns=['arrival_time_ms', 'ttft_ms', 'finish_decode_time_ms', 'declared_prefix_tokens', 'fresh_prompt_tokens', 'num_output_tokens'])
        arr = t['arrival_time_ms'].to_numpy(); first = arr + nn(t['ttft_ms'].to_pylist()); fin = nn(t['finish_decode_time_ms'].to_pylist())
        done = (fin >= lo) & (fin < hi); m = (first >= lo) & (first < hi) & np.isfinite(fin)
        r['req_s'] = round(float(done.sum()) / ((hi - lo) / 1e3), 3)
        r['req_tokens'] = {k: round(float(np.nanmean(nn(t[c].to_pylist())[m]))) for k, c in (('fresh', 'fresh_prompt_tokens'), ('prefix', 'declared_prefix_tokens'), ('output', 'num_output_tokens'))}
        r['run_dir'] = d
    open(f, 'w').write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    print(f, len(rows), 'missing', miss)
