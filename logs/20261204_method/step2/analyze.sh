#!/usr/bin/env bash
set -euo pipefail
source ../.env
D=$PWD/logs/20261204_method/step2
cd "$D/runtime"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --frozen python "$D"/reduce.py
uv run --frozen python "$D"/reduce.py reserve_runs
uv run --frozen python "$D"/curves.py
uv run --frozen python "$D"/capacity.py
uv run --frozen python "$D"/experts.py
uv run --frozen python "$D"/charts.py
uv run --frozen python "$D"/audit.py
