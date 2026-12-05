#!/usr/bin/env bash
set -euo pipefail
source ../.env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
d=logs/20261204_full_trace
uv run python "$d/metrics.py"
uv run python "$d/verify.py"
uv run python "$d/metric_tables.py"
uv run python "$d/report.py"
