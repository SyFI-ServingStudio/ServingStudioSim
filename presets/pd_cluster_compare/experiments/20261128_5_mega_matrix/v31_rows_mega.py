# MegaMoE v3.1 matrix -> artifact rows (trace "v31", mega), window [1 h, 3.5 h] as the v3.1 rows.
# Same definitions as the v3.1 rows (scratchpad ukjson2.py + e2e_fill.py): out tok/s/GPU spreads each request's
# output evenly over [first token, finish]; prefill tok/s/GPU = prefill_processed of requests whose first token is
# in the window; TTFT/TPOT/E2E over those requests; inflight = mean in-system / conc. Extra: computed prefill per
# request and extra recompute (computed - fresh) / fresh.
import json, re, glob, numpy as np, pyarrow.parquet as pq
LO, HI = 3.6e6, 12.6e6
def nn(a): return np.array([np.nan if v is None else v for v in a], float)
def opt_of(pre, run):
    if pre == 'colo_dp_lo' or pre == 'colo_dp_hi': return 'colo_dp' + re.search(r'mbt(\d+)', run).group(1)
    if pre == 'dp4x2': return 'dp4x2_' + re.search(r'mbt(\d+)', run).group(1)
    if pre == 'lcp': return 'lcp_' + re.search(r'mbt(\d+)', run).group(1)
    if pre == 'dsacp': return 'dsacp_8192'
    if pre == 'pd': return {'g8': 'pd44', 'g32': 'pd1616', 'g36': 'pd1620'}[run.split('_')[0]]
    return pre
for d in sorted(glob.glob('runs/v31/*/*/') + glob.glob('runs/v31c/*/*/')):
    pre, run = d.rstrip('/').split('/')[-2:]
    if run in ('git_snapshot', 'payloads', 'plots', 'reports') or not __import__('os').path.exists(d + 'summary.json'): continue
    s = json.load(open(d + 'summary.json')); G = s['num_gpus']
    cfg = json.load(open(d + 'raw/params.json')) if False else None
    t = pq.read_table(d + 'raw/request_slo.parquet', columns=['arrival_time_ms', 'finish_decode_time_ms', 'ttft_ms', 'tpot_mean_ms',
        'num_output_tokens', 'prefill_processed', 'declared_prefix_tokens', 'fresh_prompt_tokens', 'prefix_cache_hit_tokens'])
    arr = t['arrival_time_ms'].to_numpy(); ttft = nn(t['ttft_ms'].to_pylist()); first = arr + ttft
    fin = nn(t['finish_decode_time_ms'].to_pylist()); n = t['num_output_tokens'].to_numpy(zero_copy_only=False).astype(float)
    pp = t['prefill_processed'].to_numpy(zero_copy_only=False).astype(float); tp = nn(t['tpot_mean_ms'].to_pylist())
    decl = nn(t['declared_prefix_tokens'].to_pylist()); fresh = nn(t['fresh_prompt_tokens'].to_pylist()); hit = nn(t['prefix_cache_hit_tokens'].to_pylist())
    ok = np.isfinite(fin) & np.isfinite(first); dur = fin - first
    ov = np.where(dur > 0, np.clip(np.minimum(fin, HI) - np.maximum(first, LO), 0, None) / np.where(dur > 0, dur, 1), ((fin >= LO) & (fin < HI)).astype(float))
    W = (HI - LO) / 1e3
    out = np.nansum((n * ov)[ok]) / W / G
    m = (first >= LO) & (first < HI)
    st = lambda x, k=m: {"avg": round(float(np.nanmean(x[k])), 2), **{f"p{q}": round(float(np.nanpercentile(x[k], q)), 2) for q in (50, 90, 99)}}
    me = m & np.isfinite(fin)
    conc = int(s.get('max_concurrency', 0)) or None
    mc = json.load(open(d + 'raw/run_config.yaml')) if False else None
    import yaml
    conc = yaml.safe_load(open(d + 'raw/run_config.yaml'))['workload']['max_concurrency']
    ts = np.arange(LO, HI, 6e4); infl = np.array([((arr <= x) & ~(fin <= x)).sum() for x in ts])
    comp = decl + fresh - hit
    pre_tok = round(np.nansum(pp[m]) / W / G)
    row = {"opt": opt_of(pre, run), "trace": "v31", "mega": True, "conc": conc, "conc_per_gpu": conc / G, "gpus": G, "out_tok": round(out),
           "prefill_tok": pre_tok, "inflight": round(float(np.mean(infl)) / conc, 2), "ttft": st(ttft), "tpot": st(tp),
           "e2e": st(fin - arr, me), "tot": round(out) + pre_tok,
           "prefill_per_req": round(float(np.nanmean(comp[m]))), "extra_recompute": round(float((np.nansum(comp[m]) - np.nansum(fresh[m])) / np.nansum(fresh[m])), 3),
           "src": f"20261128_5_mega_matrix/v31/{pre}/{run} · MegaMoE · 合计 {round(out) + pre_tok:,} tok/s/GPU"}
    print(json.dumps(row, ensure_ascii=False))
