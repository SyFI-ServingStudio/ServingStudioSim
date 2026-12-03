"""16_delayer_neutral: per cell, no delayer / c70950a3 delayer (14_delayer_fix) / neutral kv_blocked ranks (window 60-210 min).
Metrics from 10_delayer/mech.py's `one()` (loaded without its side effects): tok/s/GPU =
1e6*(1/real_pf + 1/real_out) from phase_breakdown normalized, TTFT avg/p50, TPOT p50, ranks with
prefill tokens per prefill iteration, prefill tokens per prefill iteration, pure-decode iteration
share (strided cost_log), denied-pass share, timeout share of released waits, decode requests per rank;
plus neutral ranks per pass (num_neutral) for the neutral run.
Usage: uv run python logs/20261127_16_delayer_neutral/compare.py  (writes compare.json beside it)."""
import glob, json, os
import numpy as np
import pyarrow.parquet as pq

src = open("logs/20261127_10_delayer/mech.py").read()
exec(src[: src.index("runs = sys.argv")])  # defines one(), W0, W1

N = "logs/20261127_16_delayer_neutral/runs"
F = "logs/20261127_14_delayer_fix/runs"
OLD10 = "logs/20261127_10_delayer/runs"
CP12 = "logs/20261127_12_cp_delayer/runs"
cells = []
for c in (512, 1024):
    for m in (1024, 2048, 4096, 8192):
        nod = (f"logs/20261127_05_colo_r10/runs/dp8_c{c}_mbt{m}" if m == 4096
               else f"{OLD10}/nodelay/c{c}_mbt{m}")
        cells.append((f"DP-DP c{c} mbt{m}", nod, f"{F}/dpdp_c{c}_mbt{m}", f"{N}/dpdp_c{c}_mbt{m}"))
for c in (512, 1024):
    for m in (4096, 8192):
        b = f"cpcp_c{c}_mbt{m}_delay_n4"
        cells.append((f"CP-CP c{c} mbt{m}", f"{CP12}/{b}_pdFalse", f"{F}/{b}_pdTrue", f"{N}/{b}_pdTrue"))

keys = ["tok_s_gpu", "ttft_mean", "ttft_p50", "tpot_p50", "ranks_pf_mean", "pf_tok_per_pf_iter",
        "pure_decode_share", "frac_denied", "timeout_share", "dec_req_per_rank", "status_all_share",
        "neutral_per_pass"]
out = []
for name, nod, fix, neu in cells:
    row = {"cell": name}
    for tag, run in (("off", nod), ("fix", fix), ("neutral", neu)):
        if run and os.path.exists(f"{run}/reports/phase_breakdown_report.json"):
            r = one(tag, run)
            r["pure_decode_share"] = 1 - r["frac_iter_pf"]
            dl = glob.glob(f"{run}/raw/prefill_delayer/*.parquet")
            if dl:
                t = pq.read_table(dl[0])
                if "num_neutral" in t.schema.names:
                    tm = np.asarray(t.column("time_ms"))
                    nn = np.asarray(t.column("num_neutral"))[(tm >= W0) & (tm < W1)]
                    r["neutral_per_pass"] = float(nn.mean())
            row[tag] = {k: r.get(k) for k in keys}
            row[tag]["run"] = run
        else:
            row[tag] = None
    out.append(row)
json.dump(out, open("logs/20261127_16_delayer_neutral/compare.json", "w"), indent=1, default=float)


def f(v, k):
    if v is None or v.get(k) is None:
        return "-"
    x = v[k]
    if k in ("frac_denied", "timeout_share", "status_all_share", "pure_decode_share"):
        return f"{x:.3f}"
    return f"{x:.2f}" if k in ("ranks_pf_mean", "neutral_per_pass", "dec_req_per_rank") else f"{x:.0f}"


for k in keys:
    print(f"\n== {k}  (no delayer / c70950a3 / neutral)")
    for row in out:
        print(f"  {row['cell']:20s} {f(row['off'], k):>9s} {f(row['fix'], k):>9s} {f(row['neutral'], k):>9s}")
