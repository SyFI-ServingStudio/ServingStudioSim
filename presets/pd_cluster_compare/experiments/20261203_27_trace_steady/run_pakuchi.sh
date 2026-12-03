#!/bin/bash
trap '' INT TERM HUP
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
until grep -q GEN_DONE logs/20261203_27_trace_steady/gen_dedicated.log && grep -q "gen rc=" logs/20261202_26_agentx_single_trace/gen150k.log; do sleep 15; done
grep -l -i "error\|traceback" logs/20261203_27_trace_steady/gen_c*.log; grep "gen rc=" logs/20261202_26_agentx_single_trace/gen150k.log
export VIBESIM_REMOTE_CONFIG=/raid/kanzhu/ServingStudio/ServingStudioSim/remote.yaml
start=$(date +%s); echo "start $(date -u +%T)"
uv run --no-sync python -m launcher logs/20261203_27_trace_steady/*.yaml --no-analyze --remote pakuchi
echo "rc=$? elapsed=$(( $(date +%s) - start ))s end $(date -u +%T)"
