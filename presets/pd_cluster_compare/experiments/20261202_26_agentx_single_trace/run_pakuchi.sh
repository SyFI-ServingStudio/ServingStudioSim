#!/bin/bash
trap '' INT TERM HUP
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
export VIBESIM_REMOTE_CONFIG=/raid/kanzhu/ServingStudio/ServingStudioSim/remote.yaml
start=$(date +%s); echo "start $(date -u +%T)"
uv run --no-sync python -m launcher logs/20261202_26_agentx_single_trace/*.yaml --no-analyze --remote pakuchi
echo "rc=$? elapsed=$(( $(date +%s) - start ))s end $(date -u +%T)"
