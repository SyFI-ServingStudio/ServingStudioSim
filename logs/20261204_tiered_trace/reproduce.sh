#!/usr/bin/env bash
# Run at the final study revision in the ServingStudio workspace; traces are pinned.
set -euo pipefail
source ../.env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKIO_WORKER_THREADS=2
d=logs/20261204_tiered_trace
sha256sum -c logs/20261204_full_trace/trace.sha256
free -g
uv run python "$d/prepare.py"
bash "$d/wave.sh" low "$d"/presets/agentx_*_c64.yaml "$d"/presets/v31_*_c50.yaml
echo 0 > "$d/low.exit"
bash "$d/next.sh"
echo 0 > "$d/higher.exit"
bash "$d/grid.sh"
uv run python "$d/collect.py"
uv run python "$d/mbt/reduce.py" tiers
uv run python "$d/publish_tables.py"
uv run python "$d/render.py"
uv run python "$d/chart.py"
uv run python "$d/validate_result.py"
uv run python "$d/mbt/schedule.py"
uv run python "$d/mbt/reduce.py" budget
uv run python "$d/mbt/combined.py"
uv run python "$d/mbt/render.py"
uv run python "$d/mbt/figure.py"
uv run python "$d/compose_tiers.py"
uv run python "$d/mbt/verify.py"
uv run python "$d/mbt/assemble.py"
