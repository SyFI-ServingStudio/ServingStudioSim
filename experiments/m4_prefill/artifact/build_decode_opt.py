"""Add the optimal-decode keys (2d) to data.json from experiments/m4_decode/results.

usage: python3 experiments/m4_prefill/artifact/build_decode_opt.py   (then build3.py)

Inputs (experiments/m4_decode/results, branch minimax-m4):
  curves.csv              ideal64 decode curves, agentx/v31 x k0/k8 (points.py)
  breakdown.csv           wall ms per step by block (breakdown.py)
  bound_by_batch.csv, bound_by_block.csv
                          R4a / observed, bound, achieved rate vs sustained limit per kind / block, AgentX k8 (bound_by_batch.py)
  specdepth_curves.csv    k1-k8 with the per-position acceptance chain (lane wt-m4-specdepth points.py)
Keys written: dopt_curves, dopt_bd, dopt_bound, dopt_blk, dopt_spec.
"""
import csv, json
from pathlib import Path

H = Path(__file__).resolve().parent
RES = H.parents[1] / "m4_decode" / "results"
rd = lambda n: list(csv.DictReader(open(RES / n)))
D = json.load(open(H / "data.json"))

D["dopt_curves"] = [dict(trace=r["trace"], k=int(r["k"]), c=int(r["c"]), user=float(r["user_tok_s"]),
                         out=float(r["out_tok_s_gpu"]), gms=float(r["gpu_ms_out"]), batch=float(r["batch_mean"]),
                         rps=float(r["req_s_gpu"]), drift=float(r["half_drift_pct"])) for r in rd("curves.csv")]
BL = ["moe", "gemm", "attn", "indexer", "draft", "comm", "other"]
D["dopt_bd"] = [dict(trace=r["trace"], k=int(r["k"]), c=int(r["c"]), batch=float(r["batch_mean"]),
                     step=float(r["step_ms"]), **{b: float(r[b + "_ms"]) for b in BL}) for r in rd("breakdown.csv")]
bnd = lambda r: dict(c=int(r["c"]), bound=r["bound"], share=float(r["share_pct"]), fpb=float(r["flops_per_byte"]),
                    ratio=float(r["r4a_over_obs"]), ach=float(r["achieved"]), lim=float(r["limit"]), dtype=r["dtype"],
                    over=float(r["over_pct"]))
D["dopt_bound"] = [dict(kind=r["kind"], **bnd(r)) for r in rd("bound_by_batch.csv")]
D["dopt_blk"] = [dict(block=r["block"], **bnd(r)) for r in rd("bound_by_block.csv")]
D["dopt_spec"] = [dict(k=int(r["k"]), c=int(r["c"]), user=float(r["user_tok_s"]), out=float(r["out_tok_s_gpu"]),
                       batch=float(r["batch_mean"])) for r in rd("specdepth_curves.csv")
                  if r["trace"] == "agentx" and r["variant"] == "chain"]
D["dopt_spec"] += [dict(k=0, c=o["c"], user=o["user"], out=o["out"], batch=o["batch"])
                   for o in D["dopt_curves"] if o["trace"] == "agentx" and o["k"] == 0]
D["sources"].update({"decode_opt": "experiments/m4_decode/results/{curves,breakdown,bound_by_batch,bound_by_block,specdepth_curves}.csv",
                     "decode_opt_scripts": "experiments/m4_decode/{run,points,breakdown,bound_by_batch}.py, presets/ideal.yaml"})
json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print({k: len(D[k]) for k in ("dopt_curves", "dopt_bd", "dopt_bound", "dopt_blk", "dopt_spec")})
