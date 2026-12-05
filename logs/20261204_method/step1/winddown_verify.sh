#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=runtime/.venv/bin/python
for job in m4-step01-checkpoint-real m4-step01-measured-reprice m4-step01-last-coordinate;do
  while tmux has-session -t "=$job" 2>/dev/null;do sleep 5;done
done
"$p" ideal_validate.py
"$p" ideal_budget_audit.py
"$p" results_manifest.py
"$p" charts.py
"$p" report.py
"$p" validate.py tp8 dp8 owner_g4 owner_g8 cp8 cp4 cp2 cp1 pp8
NODE_PATH=/raid/kanzhu/ServingStudio/ServingStudioIntro/node_modules STUDY_CHROMIUM=/home/kanzhu/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome node check-chart.cjs
