#!/bin/bash
set -u
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../../../../../.env"
export VIBESIM_PROFILE_IMAGES='{"default_env":"vibesim-profiler-default:1d164b041d4e8891","vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111","deepinfer_wide_moe_env":"localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe"}'
repo=/raid/kanzhu/ServingStudio/wt-m4-parallel
cd "$repo/tmp/cp-prefill/collective/b200/src"
uv run --no-sync --project "$repo" python -m profiling fill --work "$d/multi_comm.json" --output-dir "$d/receipt_comm" --db "$d/measured_comm" >"$d/multi-comm.log" 2>&1
comm=$?
cd /raid/kanzhu/ServingStudio/wt-m4-pp
uv run --no-sync python -m profiling fill --work "$d/multi_experts.json" --output-dir "$d/receipt_ep8" --db "$d/measured_ep8" >"$d/multi-ep8.log" 2>&1
exit $((comm+$?))
