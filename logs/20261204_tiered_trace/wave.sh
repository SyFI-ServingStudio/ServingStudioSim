#!/usr/bin/env bash
set -euo pipefail
source ../.env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKIO_WORKER_THREADS=2
label=$1
shift
study=logs/20261204_tiered_trace
free -g
uv run python -m launcher "$@" --no-gpu --dry-run >"$study/$label.plan" 2>&1
uv run python -m launcher "$@" --no-gpu --no-plot --parallelism 8
