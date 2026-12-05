#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/../.env"
gpu=${1:-b200}
case "$gpu" in b200|b300) ;; *) exit 2 ;; esac
out=$repo/logs/20261204_cp_prefill/collective/tp8
snap=$repo/tmp/cp-prefill/collective/$gpu/tp8-src
mkdir -p "$snap/profiling"
rsync -a --exclude='profile_db*' --exclude=__pycache__ "$repo/profiling/" "$snap/profiling/"
for mod in launcher gpu reference_engines; do ln -sfn "$repo/$mod" "$snap/$mod"; done
cd "$snap"
uv run --project "$repo" --no-sync python "$repo/tools/m4/cp_collective_fused_tp8.py"
export VIBESIM_PROFILE_IMAGES='{"vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111"}'
uv run --project "$repo" --no-sync python -m launcher kernel-profile fill --work "$out/$gpu-work.json" --output-dir "$out/$gpu-output" --db "$out/$gpu-db"
