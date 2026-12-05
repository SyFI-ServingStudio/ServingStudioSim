#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=runtime/.venv/bin/python
archive=ideal_reference/"$1"
mkdir -p "$archive"
if ! test -e "$archive/saved"; then
  cp ideal*.csv "$archive/"
  for path in runs_verified/ideal ideal_reference/packed; do
    if test -d "$path"; then mv "$path" "$archive/"; fi
  done
  touch "$archive/saved"
fi
"$py" ideal_pricing.py
"$py" - <<'PY'
from ideal import preset,rolling,D
import csv
rows=list(csv.DictReader((D/'ideal_curves.csv').open()))
rolling([preset(r['trace'],int(r['c'])) for r in rows])
PY
"$py" ideal.py summary
"$py" ideal_packed.py
"$py" ideal_revision.py "$1"
"$py" ideal_packed.py --matched
"$py" ideal_compare.py
"$py" ideal_block_evidence.py
"$py" ideal_matched_audit.py
"$py" audit_workload.py
