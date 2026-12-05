#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=logs/20261204_method/step1
paths=(logs/20261204_method/step0/metrics.md logs/20261204_method/ideal/STATUS.md)
while IFS= read -r -d '' path; do paths+=("$path"); done < <(git ls-files -z -- "$d")
for file in HANDOFF.md IDEAL_CHANGELOG.md winddown_real.sh winddown_verify.sh reprice_ideal.sh ideal_revision.py notify_ideal_revision.py ideal_ep1_inputs.py ideal_packed_coverage.py ideal_reference/spec_peak_points.csv ideal_reference/spec_peak_prices.csv STATUS.md CHECKS.md FINAL.md OWNER_CORRECTION.md REPRODUCE.md setup_lanes.sh refresh.sh checkpoint.sh settle.sh main_endpoints.py freeze_study.py cp_final_run.sh cp_controls_early.py calibrated_coverage.py calibrated_wide.enabled owner_final_audit.py owner_audit.py owner_patch.py owner_impact.py owner_rerun.py qualified_run_inventory.py budget_tradeoffs.py budget_metrics.py budget_sweep.py budget_refine.py budget_details.py budget_results.py budget_report.py budget_validate.py ideal.py ideal_accuracy.py ideal_pricing.py ideal_refine.py ideal_packed.py ideal_packed_coverage.py ideal_compare.py ideal_report.py ideal_block_evidence.py ideal_matched_audit.py ideal_budget_audit.py ideal_validate.py ideal_gemm_shapes.py ideal_trace_sensitivity.py profile_holdout.py audit_workload.py ideal_single_stage.patch wide_setup.py wide_export.py wide_pricing.py wide_qualify.py wide_update.py owner_projection_grid.patch owner_grid.patch shapes.py check-chart.cjs budget_contracts.json lane-versions.json owner_saturation_steps.csv.gz owner_saturation_example.csv; do
  paths+=("$d/$file")
done
for category in ideal budget; do
  for file in "$d"/"${category}"_*.csv; do paths+=("$file"); done
done
for file in corrected_owner_runs.csv owner_moe_steps.csv owner_moe_reconciliation.csv owner_external_impact.csv early_wide_prices.csv early_ideal_prices.csv wide_pricing.csv profile_holdout.csv kernel_shapes_cp.csv host_bandwidth.csv; do paths+=("$d/$file"); done
git add -f -- "${paths[@]}"
git diff --cached --check -- "${paths[@]}" >"$d/staged-check.log" || { cat "$d/staged-check.log"; exit 1; }
git commit --only -m "$1" -- "${paths[@]}"
