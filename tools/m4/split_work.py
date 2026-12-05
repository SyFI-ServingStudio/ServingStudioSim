"""Combine launcher exports and lane work into disjoint, fillable work files."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", required=True, type=Path)
p.add_argument("--gpu", required=True)
p.add_argument("inputs", nargs="+", type=Path)
p.add_argument("--only-missing", type=Path, metavar="DB",
               help="Keep rows absent from this profile DB, using the registered argument schema.")
p.add_argument("--retarget", action="store_true",
               help="Look up these same shapes on --gpu, regardless of the input GPU.")
args = p.parse_args()
files = defaultdict(dict)
for path in args.inputs:
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt") as f:
        doc = json.load(f)
    if doc["schema_version"] != 1:
        raise ValueError(f"{path}: unrecognized schema")
    for unit in doc["units"]:
        kind, backend, gpu = (unit[k] for k in ("kernel_kind", "backend", "gpu_name"))
        if args.retarget:
            gpu = args.gpu
        if gpu != args.gpu:
            raise ValueError(f"{path}: unexpected GPU {gpu}")
        specs = unit["specs"]
        if args.only_missing:
            from profiling.db.batch import args_to_spec, coerce_args
            from profiling.db.registry import find_kernel_profiler_spec
            from profiling.db.table import MissingEntry, Table

            registered = find_kernel_profiler_spec(kind, backend)
            table = Table(registered, args.only_missing)
            typed = [coerce_args(registered.args_schema, spec) for spec in specs]
            results = table.query(typed, backend=backend, gpu_name=gpu)
            specs = [args_to_spec(arg) for arg, result in zip(typed, results, strict=True)
                     if isinstance(result, MissingEntry)]
        for spec in specs:
            group = kind
            if kind == "sparse_shared_kv_mqa_attention":
                group = "attention-decode" if spec["rows_per_request"] else "attention-prefill"
            # Collective workers share a rank group and some also bind the
            # feature dimensions once per batch. Keep their geometry homogeneous.
            if "num_gpus" in spec or "ep_size" in spec:
                dims = ("num_gpus", "ep_size", "hidden_size", "hidden_dim", "n", "k", "dtype", "fabric")
                group += "-" + "-".join(str(spec[k]) for k in dims if k in spec)
            rows = files[group].setdefault((kind, backend, gpu), {})
            rows[json.dumps(spec, sort_keys=True, separators=(",", ":"))] = spec
args.out.mkdir(parents=True, exist_ok=True)
counts = {}
for group, units in sorted(files.items()):
    work = [{"kernel_kind": k, "backend": b, "gpu_name": gpu,
             "specs": [rows[key] for key in sorted(rows)]}
            for (k, b, gpu), rows in sorted(units.items())]
    (args.out / (group + ".json")).write_text(json.dumps({"schema_version": 1, "units": work},
                                                       separators=(",", ":")) + "\n")
    counts[group] = sum(len(u["specs"]) for u in work)
for path in args.out.glob("*.json"):
    if path.stem not in counts:
        raise ValueError(f"Unexpected file {path}. Use an empty output directory.")
print(json.dumps({"specs": sum(counts.values()), "files": counts}, indent=2))
