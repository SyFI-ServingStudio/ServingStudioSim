# DP4x2 (old router, 29) vs DP4x2 sticky (32, wt-pd-cluster-sticky) vs DP8 (18 mbt8192 / 25 mbt1024,2048), window 1-3.5 h.
# out tok/s/GPU from request_state decode_tokens_cum; TTFT p50/p90 and prefill computed per request from request_slo
# (requests arriving in window); 8 GPUs per run.
import pyarrow.parquet as pq, numpy as np, os
B = "/raid/kanzhu/ServingStudio"
LO, HI = 3.6e6, 12.6e6
def stats(R):
    s = pq.read_table(R + "/raw/request_state.parquet").to_pydict()
    t, d = np.array(s["logging_time"]), np.array(s["decode_tokens_cum"])
    i0, i1 = np.searchsorted(t, LO), np.searchsorted(t, HI) - 1
    tput = (d[i1] - d[i0]) / ((t[i1] - t[i0]) / 1e3) / 8
    q = pq.read_table(R + "/raw/request_slo.parquet", columns=["arrival_time_ms", "ttft_ms", "prefill_processed"]).to_pydict()
    a = np.array(q["arrival_time_ms"]); m = (a >= LO) & (a < HI)
    tt = np.array([x if x is not None else np.nan for x in q["ttft_ms"]])[m]
    pp = np.array(q["prefill_processed"])[m]
    return tput, np.nanpercentile(tt, 50) / 1e3, np.nanpercentile(tt, 90) / 1e3, pp.mean()
for c in (512, 1024):
    for mbt in (1024, 2048, 8192):
        old = f"{B}/wt-pd-cluster/logs/20261126_29_dp4x2/runs/colo_dp4x2_v31/c{c}_b2_mbt{mbt}"
        new = f"{B}/wt-pd-cluster-sticky/logs/20261126_32_dp4x2_affine/runs/colo_dp4x2_v31/c{c}_b2_mbt{mbt}"
        dp8 = f"{B}/wt-pd-cluster/logs/20261126_18_unified_kernels/runs/colo_v31/c{c}_b2" if mbt == 8192 else f"{B}/wt-pd-cluster/logs/20261126_25_colo_chunk/runs/colo_v31/c{c}_b2_mbt{mbt}"
        row = []
        for R in (old, new, dp8):
            row.append("%.0f tok/s/GPU, TTFT %.2f/%.2f s, prefill/req %.0f" % stats(R) if os.path.isdir(R) else "missing")
        print(f"c{c} mbt{mbt}\n  dp4x2 old   : {row[0]}\n  dp4x2 sticky: {row[1]}\n  dp8         : {row[2]}")
