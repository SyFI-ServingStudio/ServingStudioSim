#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../../../../../.env"
repo=/raid/kanzhu/ServingStudio/wt-m4-parallel
cd "$repo/tmp/cp-prefill/collective/b200/src"
export VIBESIM_PROFILE_IMAGES='{"default_env":"vibesim-profiler-default:1d164b041d4e8891","vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111"}'
for f in "$d"/comm_groups/*.json;do
 n=$(basename "$f" .json)
 uv run --no-sync --project "$repo" python -m profiling fill --work "$f" --output-dir "$d/receipt_comm_groups/$n" --db "$d/measured_comm_groups"
done
