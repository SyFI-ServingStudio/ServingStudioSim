"""Distance to the batch-locked limit per kernel kind and per block, by decode batch (AgentX ideal64 k8).

usage: python experiments/m4_decode/bound_by_batch.py <snap root> [out dir]

<snap root> holds Analyzer snapshots agentx_ideal64_k8_c<C>[_limits]; loads below 2048 read the
`_limits` folder (it carries the kernel_limits_leaves payload). Every leaf of the iter cost tree is
weighted by its multiplicity (Scale n multiplies; the iter tree has no Max/Parallel nodes) and summed
per (kind, bound) and per (block, bound); block = breakdown.py's block(), so it matches breakdown.csv.

Columns:
  bound          batch-locked bound of the leaves (Analyzer `locked.bound`: compute / memory)
  share_pct      share of the iter-section leaf time at this load
  flops_per_byte FLOPs / local bytes (weighted)
  r4a_over_obs   Analyzer batch-locked sustained-limit ms (R4a) / observed ms; R4a is capped at the
                 observed ms, so 1.0 can also mean "faster than the limit"
  unit           TFLOPS (compute) or GB/s (memory)
  achieved       FLOPs or local bytes / observed time (B200 kernel time; ideal64's 1/64 is wall only)
  limit          the sustained rate of gpu/spec.json for the same work: copy_gbps for memory leaves,
                 sustained.tflops of the leaf's dtype class for compute leaves (the class whose rate
                 matches the leaf's FLOPs / R4a ms; work-weighted harmonic mean when a row mixes classes)
  dtype          that class (or "+"-joined classes); "copy" for memory
  over_pct       share of the row's observed time in leaves whose achieved rate exceeds the limit by
                 > 0.5% (cross-check: such leaves are faster than the sustained limit)
Writes <out dir>/bound_by_batch.csv (per kind) and bound_by_block.csv (per block).
"""
import collections
import csv
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from breakdown import block  # noqa: E402

LOADS = [128, 1024, 2048, 4096, 7168]
B200 = next(g for g in json.load(open(HERE.parents[1] / "gpu/spec.json"))["gpus"] if g["name"] == "B200-SXM-180GB")
COPY = B200["sustained"]["copy_gbps"]
TFLOPS = B200["sustained"]["tflops"]


def weights(sec):
    nodes = sec["nodes"]
    w = collections.defaultdict(float)

    def go(p, m):
        (k, b), = nodes[p].items()
        if k == "Leaf":
            w[b] += m
            return
        assert k in ("Sum", "Scale"), k
        n = b.get("n", 1) if k == "Scale" else 1
        for c in range(b["children"]["start"], b["children"]["end"]):
            go(c, m * n)

    go(0, 1.0)
    return w


def dtype_class(flops, r4a_ms):
    rate = flops / r4a_ms / 1e9  # TFLOPS
    return min(TFLOPS, key=lambda d: abs(TFLOPS[d] - rate))


def load(root, c):
    d = root / (f"agentx_ideal64_k8_c{c}" + ("_limits" if c < 2048 else ""))
    sec, = [s for s in json.load(open(glob.glob(str(d / "raw/cost_manifest/*.json"))[0]))["sections"] if s["section"] == "iter"]
    w = weights(sec)
    new = lambda: dict(obs=0.0, r4a=0.0, flops=0.0, bytes=0.0, work=0.0, wlim=0.0, over=0.0, dt=set())
    acc = {"kind": collections.defaultdict(new), "block": collections.defaultdict(new)}
    for r in json.load(open(d / "payloads/kernel_limits_leaves.json"))["rows"]:
        if r["section"] != "iter":
            continue
        for i, ms in enumerate(r["ms"]):
            m = w.get(i, 0)
            if not ms or not m:
                continue
            b, s4 = r["locked"]["bound"][i], r["locked"]["sustained_ms"][i]
            if b == "compute":
                dt = dtype_class(r["flops"][i], s4)
                work, lim = r["flops"][i] / 1e12, TFLOPS[dt]          # TFLOP, TFLOPS
            else:
                dt, work, lim = "copy", r["local_bytes"][i] / 1e9, COPY  # GB, GB/s
            over = work / (ms / 1e3) > lim * 1.005
            slot = sec["slots"][i]
            for lvl, key in (("kind", slot["kind"]), ("block", block(slot))):
                e = acc[lvl][(key, b)]
                e["obs"] += ms * m; e["r4a"] += s4 * m
                e["flops"] += r["flops"][i] * m; e["bytes"] += r["local_bytes"][i] * m
                e["work"] += work * m; e["wlim"] += work * m / lim
                e["over"] += ms * m if over else 0.0
                e["dt"].add(dt)
    T = sum(e["obs"] for e in acc["kind"].values())
    out = {}
    for lvl, a in acc.items():
        out[lvl] = [{"c": c, lvl: k, "bound": b, "share_pct": 100 * e["obs"] / T,
                     "flops_per_byte": e["flops"] / max(e["bytes"], 1), "r4a_over_obs": e["r4a"] / e["obs"],
                     "unit": "TFLOPS" if b == "compute" else "GB/s", "achieved": e["work"] / (e["obs"] / 1e3),
                     "limit": e["work"] / e["wlim"], "dtype": "+".join(sorted(e["dt"])),
                     "over_pct": 100 * e["over"] / e["obs"], "obs_ms": e["obs"], "r4a_ms": e["r4a"]}
                    for (k, b), e in sorted(a.items(), key=lambda x: -x[1]["obs"])]
    return out


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results"
    out.mkdir(parents=True, exist_ok=True)
    res = {c: load(root, c) for c in LOADS}
    for lvl, name in (("kind", "bound_by_batch.csv"), ("block", "bound_by_block.csv")):
        rows = [r for c in LOADS for r in res[c][lvl]]
        with (out / name).open("w") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)
    for c in LOADS:
        sh = collections.Counter()
        for r in res[c]["kind"]:
            sh[r["bound"]] += r["share_pct"]
        print(f"c{c}", {b: round(v, 1) for b, v in sh.items()})
        for r in res[c]["kind"][:7]:
            print(f"   {r['kind']:32s} {r['bound']:7s} {r['share_pct']:5.1f}%  {r['achieved']:7.0f}/{r['limit']:5.0f} {r['unit']:6s} "
                  f"{r['dtype']:14s} R4a/obs={r['r4a_over_obs']:.2f}  over={r['over_pct']:.0f}%")


if __name__ == "__main__":
    main()
