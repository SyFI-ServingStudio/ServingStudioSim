#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../../../../../.env"
cd /raid/kanzhu/ServingStudio/wt-m4-pp
export VIBESIM_PROFILE_IMAGES='{"default_env":"vibesim-profiler-default:1d164b041d4e8891","vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111","deepinfer_wide_moe_env":"localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe"}'
uv run --no-sync python -m profiling fill --work "$d/native_pp8_16384.json" --output-dir "$d/receipt_pp16" --db "$d/measured_pp16"
