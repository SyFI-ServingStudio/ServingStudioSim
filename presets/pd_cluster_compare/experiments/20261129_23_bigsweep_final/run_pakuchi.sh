#!/bin/bash
# Benchmark: rerun the 20261128_17_rerun batch (594 runs) on pakuchi with the merged sim-speed + trace-cache code
# (pd-cluster 975bee01; trace cache and binaries already on pakuchi), longest-first (default), parallelism 240. Signals ignored so a stray SIGINT/TERM on this
# host cannot stop the remote job (that happened twice on 2026-11-28).
trap '' INT TERM HUP
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
export VIBESIM_REMOTE_CONFIG=/raid/kanzhu/ServingStudio/ServingStudioSim/remote.yaml
start=$(date +%s); echo "start $(date -u +%T)"
uv run --no-sync python -m launcher logs/20261129_23_bigsweep_final/*.yaml --no-analyze --parallelism 240 --remote pakuchi
echo "rc=$? elapsed=$(( $(date +%s) - start ))s end $(date -u +%T)"
