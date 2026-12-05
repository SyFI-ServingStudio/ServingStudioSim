#!/usr/bin/env bash
set -euo pipefail
source ../.env
D=$PWD/logs/20261204_method/step2
cd "$D/runtime"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --frozen python ../reduce.py
uv run --frozen python ../reduce.py reserve_runs
uv run --frozen python ../curves.py
uv run --frozen python ../capacity.py
uv run --frozen python ../experts.py
uv run --frozen python ../charts.py
uv run --frozen python ../audit.py
