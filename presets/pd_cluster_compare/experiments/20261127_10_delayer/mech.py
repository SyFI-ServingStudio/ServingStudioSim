"""10_delayer: throughput, latency and delayer-mechanism metrics per run (window 60-210 min).
Usage: uv run python logs/20261127_10_delayer/mech.py [run_dir ...]  (default: every run in runs/ plus the old no-delay r10 cells)."""
import glob, json, os, sys
import numpy as np
import pyarrow.parquet as pq

W0, W1 = 60 * 60e3, 210 * 60e3
ROOT = "logs/20261127_10_delayer/runs"
OLD = {  # existing no-delayer r10 cells (same preset, earlier binary)
    "old/c512_mbt1024": "logs/20261127_04_colo_curve/runs_r10/c512_mbt1024",
    "old/c512_mbt2048": "logs/20261127_04_colo_curve/runs_r10/c512_mbt2048",
    "old/c512_mbt8192": "logs/20261127_05_colo_r10/runs/dp8_c512_mbt8192",
    "old/c1024_mbt1024": "logs/20261127_04_colo_curve/runs_r10/c1024_mbt1024",
    "old/c1024_mbt2048": "logs/20261127_04_colo_curve/runs_r10/c1024_mbt2048",
    "old/c1024_mbt8192": "logs/20261127_05_colo_r10/runs/dp8_c1024_mbt8192",
}


def cols(path):
    t = pq.read_table(path)
    return {n: np.asarray(t.column(n).to_pylist()) for n in t.schema.names}


class Col(np.ndarray):
    def median(self): return float(np.median(self))
    def quantile(self, q): return float(np.quantile(self, q))
    def isin(self, vals): return np.isin(self, vals)


class Frame:
    def __init__(self, c): self.c = c
    def __len__(self): return len(next(iter(self.c.values())))
    def __getattr__(self, k): return self.c[k].view(Col) if self.c[k].dtype != object else self.c[k].astype(str).view(Col)
    def __getitem__(self, m): return Frame({k: v[np.asarray(m)] for k, v in self.c.items()})


def one(name, run):
    out = {"run": name}
    p = json.load(open(f"{run}/reports/phase_breakdown_report.json"))["normalized"]
    pf, o = p["real_per_1m_prefill_tokens"], p["real_per_1m_output_tokens"]
    out["tok_s_gpu"] = 1e6 * (1 / pf + 1 / o)
    out["out_tok_s_gpu"] = 1e6 / o
    out["pf_tok_s_gpu"] = 1e6 / pf
    m = json.load(open(f"{run}/reports/slo_general_report.json"))["metrics"]
    out.update(ttft_p50=m["ttft"]["p50"], ttft_mean=m["ttft"]["mean"], tpot_p50=m["tpot"]["p50"], tpot_p90=m["tpot"]["p90"])
    # cost log (possibly strided): per iteration ranks prefilling, wall time
    t = pq.read_table(glob.glob(f"{run}/raw/cost_log/*.parquet")[0],
                      columns=["iter_id", "wall_start_ms", "total_time_ms", "groups"]).to_pylist()
    seen = {}
    for r in t:
        if W0 <= r["wall_start_ms"] < W1:
            seen[r["iter_id"]] = r
    n_pf, tt, pf_max, pf_sum, dec, has_pf = [], [], [], [], [], []
    for r in seen.values():
        g = r["groups"]
        pft = [x["prefill_tokens"] for x in g]
        n_pf.append(sum(1 for x in pft if x > 0)); tt.append(r["total_time_ms"])
        pf_max.append(max(pft)); pf_sum.append(sum(pft)); dec.append(sum(x["decode_request_count"] for x in g) / len(g))
    n_pf, tt, pf_max, pf_sum, dec = map(np.array, (n_pf, tt, pf_max, pf_sum, dec))
    hp = n_pf > 0
    out.update(iters_sampled=len(tt), frac_iter_pf=hp.mean(), ranks_pf_mean=n_pf[hp].mean(),
               iter_ms_mean=tt.mean(), iter_ms_pf=tt[hp].mean(), iter_ms_dec=tt[~hp].mean() if (~hp).any() else float("nan"),
               time_share_pf=tt[hp].sum() / tt.sum(), pf_max_over_mean=(pf_max[hp] / (pf_sum[hp] / 8)).mean(),
               pf_tok_per_pf_iter=pf_sum[hp].mean(), dec_req_per_rank=dec.mean())
    hist = np.bincount(n_pf, minlength=9) / len(n_pf)
    out["ranks_pf_hist"] = " ".join(f"{x:.2f}" for x in hist)
    # kv usage
    ks = cols(glob.glob(f"{run}/raw/kv_snapshot/*.parquet")[0])
    km = (ks["time_ms"] >= W0) & (ks["time_ms"] < W1)
    out["kv_active_gb_per_rank"] = np.mean([ks["active_kv"][km & (ks["group_id"] == g)].mean() for g in np.unique(ks["group_id"][km])]) / 1e9
    # delayer
    dl = glob.glob(f"{run}/raw/prefill_delayer/*.parquet")
    if dl:
        d = Frame(cols(dl[0]))
        d = d[(d.time_ms >= W0) & (d.time_ms < W1)]
        out["passes"] = len(d)
        out["frac_denied"] = (~d.allow).mean()
        for k in ["no_wait", "wait_success", "wait_timeout", "delay", ""]:
            out[f"r_{k or 'none'}"] = int((d.reason == k).sum())
        rel = d[d.reason.isin(["wait_success", "wait_timeout"])]
        out["waits"] = len(rel)
        out["wait_ms_p50"] = rel.wait_ms.median() if len(rel) else 0
        out["wait_ms_p90"] = rel.wait_ms.quantile(0.9) if len(rel) else 0
        out["wait_passes_mean"] = rel.wait_passes.mean() if len(rel) else 0
        out["timeout_share"] = (rel.reason == "wait_timeout").mean() if len(rel) else 0
        den = d[~d.allow]
        out["denied_nprefillable_mean"] = den.num_prefillable.mean() if len(den) else 0
        out["denied_with_chunk_running"] = den.actual_execution.mean() if len(den) else 0
        out["status_all_share"] = (d.status == "all").mean()
        rq = Frame(cols(glob.glob(f"{run}/raw/prefill_delayer_request/*.parquet")[0]))
        rq = rq[(rq.time_ms >= W0) & (rq.time_ms < W1)]
        out["req_delayed_share"] = (rq.prefill_delay_passes > 0).mean()
        out["req_delay_passes_mean"] = rq.prefill_delay_passes.mean()
    return out


runs = sys.argv[1:] or sorted(glob.glob(f"{ROOT}/*/c*"))
rows = [one(os.path.relpath(r, ROOT), r) for r in runs]
if not sys.argv[1:]:
    rows += [one(k, v) for k, v in OLD.items()]
json.dump(rows, open("logs/20261127_10_delayer/mech.json", "w"), indent=1, default=float)
for r in rows:
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, default=float))
