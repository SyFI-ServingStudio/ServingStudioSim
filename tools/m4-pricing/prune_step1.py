"""Drop the bulky raw tables of the Step 1 rerun once its reducers and the ideal
lane have read them: cost_log and prefix_cache_event go for every run except a
labeled subset kept for optimality (each operating point's high-load run, the
ideal reference endpoints). Writes the kept list next to the runs.

usage: python prune_step1.py [--apply]
"""
import csv, shutil, sys
from pathlib import Path

S1 = Path(__file__).resolve().parents[2] / "logs/20261204_method/step1"
ROOT = Path("/scratch/kanzhu/m4_rerun_20261205/step1/runs_verified")
assert (S1 / "runs_verified").resolve() == ROOT

keep = {}
for r in csv.DictReader((S1 / "operating_points.csv").open()):
    keep[f"production/{r['trace']}_{r['layout']}_c{r['c_hi']}"] = f"operating point: {r['trace']} {r['layout']} {r['point']}"
for r in csv.DictReader((S1 / "ideal_points.csv").open()):
    keep[f"ideal/{r['trace']}_virtual_c{r['c_hi']}"] = f"ideal reference: {r['trace']} {r['point']}"
assert len(keep) <= 50, len(keep)
freed = 0
for run in sorted(ROOT.glob("*/*")):
    rel = run.relative_to(ROOT).as_posix()
    if rel in keep:
        continue
    for name in ("cost_log", "prefix_cache_event"):
        d = run / "raw" / name
        if d.is_dir() and not d.is_symlink():
            assert d.resolve().is_relative_to(ROOT) and d.resolve().parent.parent == run.resolve()
            freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            if "--apply" in sys.argv:
                shutil.rmtree(d)
with (ROOT / "optimality_kept_runs.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["run", "label"])
    w.writerows(sorted(keep.items()))
print(f"kept {len(keep)} runs with cost_log; {'freed' if '--apply' in sys.argv else 'would free'} {freed/2**30:.1f} GiB")
