#!/bin/bash
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
export VIBESIM_REMOTE_CONFIG=/raid/kanzhu/ServingStudio/ServingStudioSim/remote.yaml
start=$(date +%s)
uv run python -m launcher logs/20261128_17_remote_test/test.yaml --no-analyze --remote pakuchi
echo "rc=$? elapsed=$(( $(date +%s) - start ))s"
