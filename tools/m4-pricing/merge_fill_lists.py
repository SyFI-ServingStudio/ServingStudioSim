"""Union the exported work lists per lane into one deduplicated `profiling fill`
work list per lane, and count what the borrowed-routing lane's queued fills
(wt-m4-routing work/*.json) already cover.

usage: python merge_fill_lists.py <export dir>
"""
import csv, glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROUTING_WORK = Path("/raid/kanzhu/ServingStudio/wt-m4-routing/logs/20261205_0_m4_borrowed_routing/work")
QUEUED = ["ep1_core", "ep8_core", "ep8_wide", "proxy"]


def keys(path):
    out = {}
    for u in json.loads(Path(path).read_text())["units"]:
        for s in u["specs"]:
            out[(u["kernel_kind"], u["backend"], u["gpu_name"], json.dumps(s, sort_keys=True))] = s
    return out


def main(root):
    root = Path(root)
    queued = {}
    for q in QUEUED:
        for k in keys(ROUTING_WORK / f"{q}.json"):
            queued.setdefault(k, q)
    rows, everything = [], {}
    for lane in sorted(p for p in root.iterdir() if p.is_dir()):
        specs = {}
        for f in sorted(lane.glob("*.work.json")):
            specs.update(keys(f))
        everything.update(specs)
        units = defaultdict(list)
        for (kind, backend, gpu, _), s in sorted(specs.items(), key=lambda x: x[0]):
            units[(kind, backend, gpu)].append(s)
        (root / f"fill_{lane.name}.json").write_text(json.dumps({"schema_version": 1, "units": [
            dict(kernel_kind=k, backend=b, gpu_name=g, specs=v) for (k, b, g), v in units.items()]}))
        by = Counter((k, b) for (k, b, _, _) in specs)
        cov = Counter(queued[x] for x in specs if x in queued)
        rows.append(dict(lane=lane.name, unique_missing=len(specs),
                         in_routing_queue=sum(cov.values()), routing_batches=" ".join(f"{q}={n}" for q, n in sorted(cov.items())),
                         new_beyond_routing_queue=len(specs) - sum(cov.values()),
                         by_kind=" ".join(f"{k}:{b}={n}" for (k, b), n in sorted(by.items()))))
    new = {k: s for k, s in everything.items() if k not in queued}
    rows.append(dict(lane="ALL (deduplicated)", unique_missing=len(everything), in_routing_queue=len(everything) - len(new),
                     routing_batches="", new_beyond_routing_queue=len(new),
                     by_kind=" ".join(f"{k}:{b}={n}" for (k, b), n in sorted(Counter((k, b) for (k, b, _, _) in new).items()))))
    units = defaultdict(list)
    for (kind, backend, gpu, _), s in sorted(new.items(), key=lambda x: x[0]):
        units[(kind, backend, gpu)].append(s)
    (root / "fill_new_beyond_routing_queue.json").write_text(json.dumps({"schema_version": 1, "units": [
        dict(kernel_kind=k, backend=b, gpu_name=g, specs=v) for (k, b, g), v in units.items()]}))
    with (root / "missing_by_lane.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1])
