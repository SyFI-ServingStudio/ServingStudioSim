#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source ../.env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=logs/20261204_scale
for script in details.py 'compare.py --export' load_crossings.py audit.py at100_rank.py prefill_export.py grid_anchor.py fit_export.py extra_steps.py report.py make_charts.py; do
    uv run --frozen python "$d/${script%% *}" ${script#"${script%% *}"}
done
