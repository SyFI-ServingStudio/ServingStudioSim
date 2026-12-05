#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=runtime/.venv/bin/python
if [ "$1" = main ]; then
    "$py" summarize.py
    "$py" alternatives.py
    "$py" bandwidth.py --reduce
    "$py" fairness.py --reduce
    "$py" windows.py
    "$py" coverage.py
    "$py" peaks.py
    "$py" qualified_run_inventory.py
    "$py" owner_final_audit.py
    "$py" freeze_study.py
else
    "$py" budget_results.py
    "$py" budget_validate.py
    "$py" budget_tradeoffs.py
fi
