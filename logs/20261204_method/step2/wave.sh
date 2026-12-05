#!/usr/bin/env bash
set -euo pipefail
source ../.env
D=$PWD/logs/20261204_method/step2
label=$1
shift
cd "$D/runtime"
export VIBESIM_PROFILE_DB=$(python3 -c "import sys;sys.path.insert(0,'$D/../../../tools/m4-pricing');from m4_pricing import profile_db;print(profile_db('$D/runtime'))")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=1 SERVINGSTUDIO_NO_GPU=1
# A single cross-wave lock enforces the job-wide simulation limit even on retries.
exec 9>"$D/slots.lock"
flock 9
free -g
while (( $(free -g | awk '/^Mem:/{print $7}') <= 200 )); do sleep 10; free -g; done
uv run --frozen python -m launcher "$@" --dry-run --no-analyze --no-gpu > "$D/$label.plan" 2>&1
uv run --frozen python -m launcher "$@" --no-analyze --no-gpu --no-plot --parallelism ${M4_POOL:-20}
