#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=runtime/.venv/bin/python
wait_job() { while tmux has-session -t "=$1" 2>/dev/null; do sleep 8; done; }
case "$1" in
  primary)
    wait_job m4-step01-wide-final
    "$py" main_endpoints.py
    "$py" summarize.py
    "$py" lane_controls.py owner_g8,owner_g4
    ;;
  budgets)
    wait_job m4-step01-wide-final
    wait_job m4-step01-wide-fixed
    "$py" budget_sweep.py tp8,dp8,owner_g4,owner_g8
    "$py" budget_refine.py tp8,dp8,owner_g4,owner_g8
    ;;
  final)
    for job in m4-step01-settle-main m4-step01-settle-budget m4-step01-cp-main-final m4-step01-cp-budget-final m4-step01-ideal-largest m4-step01-ideal-window; do wait_job "$job"; done
    bash refresh.sh tp8 dp8 owner_g4 owner_g8 cp8 cp4 cp2 cp1 pp8
    NODE_PATH=/raid/kanzhu/ServingStudio/ServingStudioIntro/node_modules STUDY_CHROMIUM=/home/kanzhu/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome node check-chart.cjs
    ;;
esac
