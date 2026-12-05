#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../../../../../.env"
repo=/raid/kanzhu/ServingStudio/wt-m4-parallel
cd "$repo/tmp/cp-prefill/one-src"
export VIBESIM_PROFILE_IMAGES='{"default_env":"vibesim-profiler-default:1d164b041d4e8891","vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111"}'
uv run --no-sync --project "$repo" python -m profiling fill --work "$d/single_extra.json" --output-dir "$d/receipt_extra" --db "$d/measured_extra"
