"""14_delayer_fix: per cell, old delayer vs fixed delayer vs no delayer (window 60-210 min).
Metrics from 10_delayer/mech.py's `one()` (loaded without its side effects): tok/s/GPU =
1e6*(1/real_pf + 1/real_out) from phase_breakdown normalized, TTFT avg/p50, TPOT p50, ranks with
prefill tokens per prefill iteration and prefill tokens per prefill iteration (strided cost_log),
share of denied passes, timeout share of released waits.
Usage: uv run python logs/20261127_14_delayer_fix/compare.py  (writes compare.json beside it)."""
import json, os

src = open("logs/20261127_10_delayer/mech.py").read()
exec(src[: src.index("runs = sys.argv")])  # defines one(), W0, W1

F = "logs/20261127_14_delayer_fix/runs"
OLD10 = "logs/20261127_10_delayer/runs"
CP12 = "logs/20261127_12_cp_delayer/runs"
cells = []
for c in (512, 1024):
    for m in (1024, 2048, 4096, 8192):
        nod = (f"logs/20261127_05_colo_r10/runs/dp8_c{c}_mbt{m}" if m == 4096
               else f"{OLD10}/nodelay/c{c}_mbt{m}")
        old = None if m == 4096 else f"{OLD10}/delay/c{c}_mbt{m}"
        cells.append((f"DP-DP c{c} mbt{m}", old, f"{F}/dpdp_c{c}_mbt{m}", nod))
for c in (512, 1024):
    for m in (4096, 8192):
        b = f"cpcp_c{c}_mbt{m}_delay_n4"
        cells.append((f"CP-CP c{c} mbt{m}", f"{CP12}/{b}_pdTrue", f"{F}/{b}_pdTrue", f"{CP12}/{b}_pdFalse"))

keys = ["tok_s_gpu", "ttft_mean", "ttft_p50", "tpot_p50", "ranks_pf_mean", "pf_tok_per_pf_iter",
        "frac_denied", "timeout_share", "status_all_share"]
out = []
for name, old, fix, nod in cells:
    row = {"cell": name}
    for tag, run in (("old", old), ("fix", fix), ("off", nod)):
        if run and os.path.exists(f"{run}/reports/phase_breakdown_report.json"):
            r = one(tag, run)
            row[tag] = {k: r.get(k) for k in keys}
            row[tag]["run"] = run
        else:
            row[tag] = None
    out.append(row)
json.dump(out, open("logs/20261127_14_delayer_fix/compare.json", "w"), indent=1, default=float)


def f(v, k):
    if v is None:
        return "-"
    x = v.get(k)
    if x is None:
        return "-"
    return f"{x:.3f}" if k in ("frac_denied", "timeout_share", "status_all_share") else (
        f"{x:.2f}" if k == "ranks_pf_mean" else f"{x:.0f}")


for k in keys:
    print(f"\n== {k}  (old delayer / fixed delayer / no delayer)")
    for row in out:
        print(f"  {row['cell']:20s} {f(row['old'], k):>9s} {f(row['fix'], k):>9s} {f(row['off'], k):>9s}")
