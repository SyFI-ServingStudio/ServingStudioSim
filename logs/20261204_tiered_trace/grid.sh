set -euo pipefail
source ../.env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKIO_WORKER_THREADS=2
free -g
uv run python logs/20261204_tiered_trace/grid.py
