#!/bin/bash
# Whole 20261128_17 batch on pakuchi (256 cores). Traces pre-seeded with rsync -z (zstd) into the previous src version.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
export VIBESIM_REMOTE_CONFIG=/raid/kanzhu/ServingStudio/ServingStudioSim/remote.yaml
start=$(date +%s)
uv run python -m launcher logs/20261128_17_rerun/*.yaml --no-analyze --parallelism 240 --remote pakuchi
echo "rc=$? elapsed=$(( $(date +%s) - start ))s"
