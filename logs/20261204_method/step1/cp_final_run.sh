#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=runtime/.venv/bin/python
"$p" lane_scan.py cp8,cp4,cp2,cp1
"$p" refine_crossing.py cp8,cp4,cp2,cp1 --rounds 4
"$p" summarize.py
"$p" lane_controls.py cp8,cp4,cp2,cp1
