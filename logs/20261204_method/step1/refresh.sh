#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=runtime/.venv/bin/python
"$py" summarize.py
"$py" alternatives.py
"$py" bandwidth.py --reduce
"$py" fairness.py --reduce
"$py" windows.py
"$py" coverage.py
"$py" peaks.py
"$py" results_manifest.py
"$py" qualified_run_inventory.py
"$py" owner_final_audit.py
"$py" ideal_gemm_shapes.py
"$py" freeze_study.py
"$py" ideal.py summary
"$py" ideal_packed.py
"$py" ideal_packed.py --matched
"$py" ideal_compare.py
"$py" ideal_block_evidence.py
"$py" ideal_matched_audit.py
"$py" audit_workload.py
"$py" ideal_validate.py
"$py" budget_results.py
"$py" budget_validate.py
"$py" budget_tradeoffs.py
"$py" ideal_budget_audit.py
"$py" charts.py
"$py" report.py
"$py" validate.py "$@"
