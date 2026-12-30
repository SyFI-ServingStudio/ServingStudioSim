"""Balance a pipeline-parallel layer split from finished PP runs.

A pipeline's steady-state throughput is set by its busiest stage, so the split
(`layer_partition`, vLLM's `VLLM_PP_LAYER_PARTITION`) should even out stage
time. This tool measures what one layer of each kind costs on the run's own
workload, then searches contiguous splits for the smallest bottleneck.

Inputs are PP run directories (a launcher `log_dir` with `raw/cost_manifest/`
and the analyzer's `reports/kernel_time_share_report.json`). Use runs whose
load keeps every stage busy (the saturated point of a sweep), since a split
balanced for an idle pipeline balances nothing.

## How it measures

- Each stage's cost manifest says which layers every slot prices
  (`slot_origins[].layers`); a slot without layers is fixed per stage
  (embedding on the first stage, lm_head on the last). Layers that run the same
  slots are one kind.
- The kernel-time report gives each worker's time per slot name. Slots of one
  name run the same kernel, so their time is divided evenly over the calls they
  stand for, and a layer costs the sum over its calls. Every stage runs the same
  microbatches over the same contexts, so a kind's cost does not depend on which
  stage runs the layer; the tool prints how far the stages disagree.
- A fixed slot is billed to the first stage, the last stage, or every stage,
  by which stages carry it, so the runs need at least two stages.
- Predicted stage time is then the sum over its layers plus its fixed slots.
  The tool reproduces each run's own stage times as a check before it searches.

It models compute only: no activation transfer and no pipeline bubble, so read
its gain as the change in the busiest stage's kernel time, then confirm with a
simulated run of the chosen split. On GLM-5.3-Flash NVFP4 TraceLab saturated
simulations it scored vLLM's PP4 split 3.4% behind [12, 11, 11, 11]; simulating
both splits measured 2.8-2.9%, and a split it scored as tied measured within 0.2%.

## Usage

    uv run python tools/pp-layer-balance/pp_layer_balance.py <run_dir>... \\
        [--pp-size 8] [--each-stage-needs 'dsa.*'] [--top 5] [--tolerance 0.02] \\
        [--json out.json]

- Several runs (e.g. the saturated point of two trace policies) are weighed
  equally: each run's costs are normalized to its own total before summing.
- `--pp-size` targets another pipeline depth from the same runs (default: the
  runs' own); per-layer costs carry over.
- `--each-stage-needs GLOB` rejects splits with a stage holding no layer that
  runs a call matching GLOB (repeatable). GLM-5.3-Flash needs `'dsa.*'`: vLLM's hybrid
  cache grouping cannot place KDA state on a stage without a DSA layer.
- `--json` writes every listed split and the recommended `layer_partition`.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# Splits within tolerance are enumerated; past this many, widen nothing further.
MAX_SPLITS = 100_000
STAGE_RE = re.compile(r"pipeline stage (\d+) of (\d+)")


@dataclass
class Stage:
    index: int
    # Slot name in the report -> without the stage's prefix, as the fields below name it.
    slot_names: dict[str, str] = field(default_factory=dict)
    # Slot -> how often each layer calls it.
    layer_calls: dict[str, Counter[int]] = field(default_factory=dict)
    fixed: set[str] = field(default_factory=set)  # slots outside any layer
    kernels: dict[str, tuple[str, str]] = field(default_factory=dict)  # slot -> kernel kind, config

    def layers(self) -> list[int]:
        return sorted(set().union(*self.layer_calls.values()))

    def calls_of(self, layer: int) -> frozenset:
        """What tells a layer's kind: its slots, their kernels, and how often it calls them."""
        return frozenset(
            (slot, *self.kernels[slot], calls[layer])
            for slot, calls in self.layer_calls.items()
            if layer in calls
        )


@dataclass
class Run:
    path: Path
    num_stages: int
    stages: list[Stage]
    layer_cost: dict[frozenset, float]  # kind -> ms per layer
    fixed_cost: dict[str, float]  # "first" / "last" / "every" -> ms
    stage_ms: list[float]  # each worker's measured kernel time
    spread: dict[frozenset, float]  # kind -> max relative deviation of per-layer cost across stages
    kind_of_layer: dict[int, frozenset]


def parse_manifest(path: Path) -> Stage:
    section = json.loads(path.read_text())["sections"]
    if len(section) != 1:
        sys.exit(f"{path}: expected one manifest section, found {len(section)}")
    manifest = section[0]
    root = STAGE_RE.search(manifest["node_labels"][0] or "")
    if not root:
        sys.exit(f"{path}: root label is not a pipeline stage: {manifest['node_labels'][0]!r}")
    if not manifest.get("slot_origins"):
        sys.exit(f"{path}: the manifest does not say which layers its slots price")
    stage = Stage(index=int(root.group(1)))
    for slot, origin in zip(manifest["slots"], manifest["slot_origins"], strict=True):
        name = slot["name"][slot["name"].index(f".{origin['call']}") + 1 :]
        kernel = (slot["kind"], json.dumps(slot["kernel_config"], sort_keys=True))
        if stage.kernels.setdefault(name, kernel) != kernel:
            sys.exit(
                f"{path}: two slots named {name} run different kernels; the report "
                "pools a name's slots, so their time cannot be divided"
            )
        stage.slot_names[slot["name"]] = name
        layers = origin.get("layers")
        if layers:
            stage.layer_calls.setdefault(name, Counter()).update(layers)
        else:
            stage.fixed.add(name)
    clash = stage.fixed & set(stage.layer_calls)
    if clash:
        sys.exit(f"{path}: slots both inside and outside layers: {sorted(clash)[:3]}")
    return stage


def load_run(path: Path) -> Run:
    manifests = sorted((path / "raw/cost_manifest").glob("*.json"))
    if not manifests:
        sys.exit(f"{path}: no raw/cost_manifest/*.json")
    stages = sorted((parse_manifest(m) for m in manifests), key=lambda s: s.index)
    n = len(stages)
    if [s.index for s in stages] != list(range(n)):
        sys.exit(
            f"{path}: stage manifests are not one pipeline (stages {[s.index for s in stages]}); "
            "runs with several pipeline replicas are not supported"
        )
    kind_of_layer = {}
    for s in stages:
        for layer in s.layers():
            if layer in kind_of_layer:
                sys.exit(f"{path}: layer {layer} appears on two stages")
            kind_of_layer[layer] = s.calls_of(layer)
    if sorted(kind_of_layer) != list(range(len(kind_of_layer))):
        sys.exit(f"{path}: layers do not cover 0..{len(kind_of_layer) - 1}")
    if n < 2:
        sys.exit(f"{path}: one stage cannot tell first-stage from last-stage fixed costs")
    start = 0
    for s in stages:
        layers = s.layers()
        if layers != list(range(start, start + len(layers))):
            sys.exit(f"{path}: stage {s.index} layers {layers} do not follow layer {start - 1}")
        start += len(layers)

    report = json.loads((path / "reports/kernel_time_share_report.json").read_text())
    workers = sorted(report["totals"]["workers"], key=lambda w: w["worker_id"])
    if [w["worker_id"] for w in workers] != list(range(n)):
        sys.exit(
            f"{path}: report workers {[w['worker_id'] for w in workers]} are not stages 0..{n - 1}"
        )

    per_stage_cost: dict[frozenset, list[float]] = {}
    fixed_ms: dict[str, list[float]] = {}  # fixed slot -> ms on each stage
    for s in stages:
        for slot in s.fixed:
            fixed_ms.setdefault(slot, [0.0] * n)
    for s, w in zip(stages, workers):
        layer_ms = dict.fromkeys(s.layers(), 0.0)
        for seg in w["segments"]:
            slot, ms = s.slot_names.get(seg["position"]), seg["kernel_time_ms"]
            if slot is None:
                sys.exit(
                    f"{path}: stage {s.index} reports position {seg['position']} "
                    "that its manifest lacks"
                )
            if slot in s.fixed:
                fixed_ms[slot][s.index] += ms
                continue
            calls = s.layer_calls[slot]
            for layer, count in calls.items():
                layer_ms[layer] += ms * count / calls.total()
        by_kind: dict[frozenset, list[float]] = {}
        for layer, ms in layer_ms.items():
            by_kind.setdefault(kind_of_layer[layer], []).append(ms)
        for kind, costs in by_kind.items():
            per_stage_cost.setdefault(kind, []).append(sum(costs) / len(costs))

    layer_cost = {k: sum(v) / len(v) for k, v in per_stage_cost.items()}
    spread = {
        k: max(abs(x - layer_cost[k]) for x in v) / layer_cost[k] if layer_cost[k] else 0.0
        for k, v in per_stage_cost.items()
    }
    # Fixed slots: by which stages carry them (the first, the last, or all).
    fixed_cost = {"first": 0.0, "last": 0.0, "every": 0.0}
    for slot, ms in fixed_ms.items():
        on = [s.index for s in stages if slot in s.fixed]
        if on == list(range(n)):
            fixed_cost["every"] += sum(ms) / n
        elif on == [0]:
            fixed_cost["first"] += ms[0]
        elif on == [n - 1]:
            fixed_cost["last"] += ms[-1]
        else:
            sys.exit(f"{path}: fixed slot {slot} runs on stages {on}, not the first, last or all")
    return Run(
        path,
        n,
        stages,
        layer_cost,
        fixed_cost,
        [w["kernel_time_ms"] for w in workers],
        spread,
        kind_of_layer,
    )


def stage_cost(run: Run, lo: int, hi: int, index: int, num_stages: int) -> float:
    cost = (
        sum(run.layer_cost[run.kind_of_layer[layer]] for layer in range(lo, hi))
        + run.fixed_cost["every"]
    )
    if index == 0:
        cost += run.fixed_cost["first"]
    if index == num_stages - 1:
        cost += run.fixed_cost["last"]
    return cost


def kind_names(kinds: set[frozenset]) -> dict[frozenset, str]:
    """Name each kind by the call groups (`dsa`, `moe`) that not every kind has."""
    groups = {kind: {slot.split(".")[0] for slot, *_ in kind} for kind in kinds}
    common = set.intersection(*groups.values())
    names = {kind: "+".join(sorted(own - common)) or "layer" for kind, own in groups.items()}
    repeats = Counter(names.values())
    order = sorted(kinds, key=lambda kind: (names[kind], sorted(kind)))
    seen: Counter[str] = Counter()
    for kind in order:
        name = names[kind]
        seen[name] += 1
        if repeats[name] > 1:
            names[kind] = f"{name} #{seen[name]}"
    return names


def runs_call(kind: frozenset, glob: str) -> bool:
    return any(fnmatch.fnmatch(slot, glob) for slot, *_ in kind)


def vllm_default(num_layers: int, pp: int) -> list[int]:
    """vLLM `get_pp_indices`: the remainder goes to the stages before the last, nearest it first."""
    sizes = [num_layers // pp] * pp
    for i in range(2, num_layers % pp + 2):
        sizes[pp - i] += 1
    return sizes


def ranges(sizes):
    out, start = [], 0
    for n in sizes:
        out.append((start, start + n))
        start += n
    return out


def stage_ranges(run: Run):
    out = []
    for s in run.stages:
        layers = s.layers()
        out.append((layers[0], layers[-1] + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--pp-size", type=int)
    ap.add_argument("--each-stage-needs", action="append", default=[], metavar="GLOB")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="list splits whose bottleneck is within this fraction of the best (default 0.02)",
    )
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    runs = [load_run(p) for p in args.runs]
    kinds = runs[0].kind_of_layer
    for r in runs[1:]:
        if r.kind_of_layer != kinds:
            sys.exit(
                f"{r.path}: layer kinds differ from {runs[0].path}; mix runs of one model only"
            )
    num_layers = len(kinds)
    pp = runs[0].num_stages if args.pp_size is None else args.pp_size
    if not 1 <= pp <= num_layers:
        sys.exit(f"--pp-size must be in 1..{num_layers}, got {pp}")
    if args.tolerance < 0 or args.top < 1:
        sys.exit("--tolerance must be >= 0 and --top >= 1")
    for glob in args.each_stage_needs:
        if not any(runs_call(kind, glob) for kind in set(kinds.values())):
            sys.exit(f"--each-stage-needs {glob!r} matches no call of any layer")

    print(f"{num_layers} layers; per-layer cost by kind (ms; max spread across stages):")
    for r in runs:
        print(f"  {r.path}")
        for kind, name in sorted(kind_names(set(r.layer_cost)).items(), key=lambda item: item[1]):
            n = sum(1 for k in kinds.values() if k == kind)
            print(f"    {name:32} x{n:<3} {r.layer_cost[kind]:12,.1f}  spread {r.spread[kind]:.2%}")
        print(
            f"    fixed: first {r.fixed_cost['first']:,.1f}  last {r.fixed_cost['last']:,.1f}  "
            f"every {r.fixed_cost['every']:,.1f}"
        )
        own = [stage_cost(r, lo, hi, i, r.num_stages) for i, (lo, hi) in enumerate(stage_ranges(r))]
        if min(r.stage_ms) <= 0:
            sys.exit(f"{r.path}: a stage reports no kernel time; use a run that loads every stage")
        err = max(abs(a - b) / b for a, b in zip(own, r.stage_ms))
        print(f"    check: rebuilt stage times vs report, max error {err:.3%}")
        if err > 0.01:
            sys.exit(
                "    rebuilt stage times disagree with the report by >1%; the attribution is wrong"
            )

    # Normalize each run to its own total so every run weighs the same.
    totals = [sum(r.stage_ms) for r in runs]

    def cost(lo, hi, i):
        return sum(stage_cost(r, lo, hi, i, pp) / t for r, t in zip(runs, totals))

    def feasible(lo, hi):
        present = {kinds[layer] for layer in range(lo, hi)}
        return all(any(runs_call(kind, glob) for kind in present) for glob in args.each_stage_needs)

    # Min-max contiguous split by DP, then every split within tolerance of it.
    INF = float("inf")
    best = [[INF] * (num_layers + 1) for _ in range(pp + 1)]
    best[0][0] = 0.0
    seg = {}
    for i in range(1, pp + 1):
        for hi in range(i, num_layers + 1):
            for lo in range(i - 1, hi):
                if best[i - 1][lo] == INF:
                    continue
                key = (lo, hi, i - 1)
                if key not in seg:
                    seg[key] = cost(lo, hi, i - 1) if feasible(lo, hi) else INF
                c = seg[key]
                best[i][hi] = min(best[i][hi], max(best[i - 1][lo], c))
    optimum = best[pp][num_layers]
    if optimum == INF:
        sys.exit(f"no PP{pp} split satisfies --each-stage-needs {args.each_stage_needs}")
    bound = optimum * (1 + args.tolerance)
    found = []

    def dfs(i, lo, sizes, worst, sq):
        if len(found) >= MAX_SPLITS:
            return
        if i == pp:
            if lo == num_layers:
                found.append((worst, sq, sizes))
            return
        for hi in range(lo + 1, num_layers - (pp - i - 1) + 1):
            c = seg.get((lo, hi, i))
            if c is None:
                c = seg[(lo, hi, i)] = cost(lo, hi, i) if feasible(lo, hi) else INF
            if c <= bound:
                dfs(i + 1, hi, sizes + [hi - lo], max(worst, c), sq + c * c)

    dfs(0, 0, [], 0.0, 0.0)
    if len(found) >= MAX_SPLITS:
        print(f"note: stopped at {MAX_SPLITS:,} splits within tolerance; lower --tolerance")
    found.sort(key=lambda x: (x[0], x[1]))

    def describe(sizes):
        cs = [cost(lo, hi, i) for i, (lo, hi) in enumerate(ranges(sizes))]
        return max(cs), max(cs) / (sum(cs) / len(cs)) - 1, cs

    rows = []
    reference = [("vLLM default", vllm_default(num_layers, pp))]
    if pp == runs[0].num_stages:
        own = [hi - lo for lo, hi in stage_ranges(runs[0])]
        if own != reference[0][1]:
            reference.append(("run's split", own))
    for name, sizes in reference:
        if not all(feasible(lo, hi) for lo, hi in ranges(sizes)):
            print(f"note: {name} {sizes} violates --each-stage-needs; it cannot be served")
    base = describe(reference[-1][1])[0]
    print(
        f"\nPP{pp} splits (stage cost = share of each run's total, summed over runs; "
        f"gain = bottleneck vs {reference[-1][0]}):"
    )
    print(f"  {'split':42} {'bottleneck':>10} {'imbalance':>9} {'gain':>7}  stage costs")
    for name, sizes in reference + [
        (f"best #{k + 1}", s) for k, (_, _, s) in enumerate(found[: args.top])
    ]:
        worst, imb, cs = describe(sizes)
        rows.append(
            {
                "name": name,
                "layer_partition": sizes,
                "bottleneck": worst,
                "imbalance": imb,
                "gain": base / worst - 1,
                "stage_costs": cs,
            }
        )
        print(
            f"  {name + ' ' + str(sizes):42} {worst:10.4f} {imb:9.2%} {base / worst - 1:+7.2%}  "
            + " ".join(f"{c:.3f}" for c in cs)
        )
    keep = reference[-1]
    keep_feasible = all(feasible(lo, hi) for lo, hi in ranges(keep[1]))
    if keep_feasible and base <= found[0][0] * (1 + 1e-9):
        # A tie is no reason to move layers: keep the split that already runs.
        print(f"\n{keep[0]} is already optimal; the remaining imbalance is layer granularity.")
        chosen = keep[1]
    else:
        print()
        chosen = found[0][2]
    print(f"layer_partition: {chosen}")
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "runs": [str(r.path) for r in runs],
                    "pp_size": pp,
                    "each_stage_needs": args.each_stage_needs,
                    "splits": rows,
                    "layer_partition": chosen,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
