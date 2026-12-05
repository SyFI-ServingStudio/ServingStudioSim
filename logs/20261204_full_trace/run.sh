#!/usr/bin/env bash
set -euo pipefail
source ../.env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKIO_WORKER_THREADS=2
study=logs/20261204_full_trace
uv run python "$study/prepare.py"
presets=("$study"/presets/*.yaml)
uv run python -m launcher "${presets[@]}" --no-gpu --dry-run >"$study/plan.log" 2>&1
rg '^\[plan\] 42 run' "$study/plan.log"
uv run python -m launcher "${presets[@]}" --no-gpu --no-plot --parallelism 8
