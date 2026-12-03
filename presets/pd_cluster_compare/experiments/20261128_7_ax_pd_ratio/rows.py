# Generic run -> artifact row (same definitions as ax_rows.py / v31 rows): rows.py <trace> <mega 0|1> <LO_min> <HI_min> <opt_template> <run dirs...>
# opt_template may use {pre} (parent dir) and {run}, {mbt} (prefill mbt from the run name) and {shape}.
import json, re, sys, numpy as np, pyarrow.parquet as pq, yaml
tr, mega, lo, hi, tmpl = sys.argv[1], sys.argv[2] == '1', float(sys.argv[3]) * 6e4, float(sys.argv[4]) * 6e4, sys.argv[5]
def nn(a): return np.array([np.nan if v is None else v for v in a], float)
for d in sys.argv[6:]:
    d = d.rstrip('/'); pre, run = d.split('/')[-2:]
    s = json.load(open(d + '/summary.json')); G = s['num_gpus']
    conc = yaml.safe_load(open(d + '/raw/run_config.yaml'))['workload']['max_concurrency']
    t = pq.read_table(d + '/raw/request_slo.parquet', columns=['arrival_time_ms', 'finish_decode_time_ms', 'ttft_ms', 'tpot_mean_ms',
        'num_output_tokens', 'prefill_processed', 'declared_prefix_tokens', 'fresh_prompt_tokens', 'prefix_cache_hit_tokens'])
    arr = t['arrival_time_ms'].to_numpy(); ttft = nn(t['ttft_ms'].to_pylist()); first = arr + ttft
    fin = nn(t['finish_decode_time_ms'].to_pylist()); n = t['num_output_tokens'].to_numpy(zero_copy_only=False).astype(float)
    pp = t['prefill_processed'].to_numpy(zero_copy_only=False).astype(float); tp = nn(t['tpot_mean_ms'].to_pylist())
    decl = nn(t['declared_prefix_tokens'].to_pylist()); fresh = nn(t['fresh_prompt_tokens'].to_pylist()); hit = nn(t['prefix_cache_hit_tokens'].to_pylist())
    ok = np.isfinite(fin) & np.isfinite(first); dur = fin - first
    ov = np.where(dur > 0, np.clip(np.minimum(fin, hi) - np.maximum(first, lo), 0, None) / np.where(dur > 0, dur, 1), ((fin >= lo) & (fin < hi)).astype(float))
    W = (hi - lo) / 1e3; out = np.nansum((n * ov)[ok]) / W / G; m = (first >= lo) & (first < hi); me = m & np.isfinite(fin)
    st = lambda x, k=m: {"avg": round(float(np.nanmean(x[k])), 2), **{f"p{q}": round(float(np.nanpercentile(x[k], q)), 2) for q in (50, 90, 99)}}
    ts = np.arange(lo, hi, 6e4); infl = np.array([((arr <= x) & ~(fin <= x)).sum() for x in ts])
    comp = decl + fresh - hit; pre_tok = round(np.nansum(pp[m]) / W / G)
    mb = re.search(r'mbt(\d+)', run); sh = run.rsplit('_c', 1)[0]
    row = {"opt": tmpl.format(pre=pre, run=run, mbt=mb.group(1) if mb else '', shape=sh), "trace": tr, "mega": mega, "conc": conc, "conc_per_gpu": conc / G, "gpus": G,
           "out_tok": round(out), "prefill_tok": pre_tok, "inflight": round(float(np.mean(infl)) / conc, 2), "ttft": st(ttft), "tpot": st(tp), "e2e": st(fin - arr, me),
           "tot": round(out) + pre_tok, "prefill_per_req": round(float(np.nanmean(comp[m]))), "extra_recompute": round(float((np.nansum(comp[m]) - np.nansum(fresh[m])) / np.nansum(fresh[m])), 3),
           "req_s": round(float(((fin >= lo) & (fin < hi)).sum()) / W, 3),
           "req_tokens": {"fresh": round(float(np.nanmean(fresh[me]))), "prefix": round(float(np.nanmean(decl[me]))), "output": round(float(np.nanmean(n[me])))},
           "src": f"{d.split('logs/')[-1]}" + (" · MegaMoE" if mega else "") + f" · 合计 {round(out) + pre_tok:,} tok/s/GPU"}
    if not mega: row.pop("mega")
    print(json.dumps(row, ensure_ascii=False))
