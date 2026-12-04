#!/bin/bash
# Stage B: wait for the 150k trace (generated outside the checkout) and for stage A's ship to finish, move the trace
# into trace/pd_cluster, then launch the remaining points on pakuchi.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
until grep -q "gen rc=0" /raid/kanzhu/ServingStudio/tmp/tracegen/gen150k.log; do grep -q "gen rc=[1-9]" /raid/kanzhu/ServingStudio/tmp/tracegen/gen150k.log && { echo GEN_FAILED; exit 1; }; sleep 10; done
until grep -qE "started on|rc=" logs/20261203_27a_trace_steady_early/pakuchi2.log; do sleep 10; done
mv /raid/kanzhu/ServingStudio/tmp/tracegen/agentx_turn0_150k.* trace/pd_cluster/ && echo "moved $(date -u +%T)"
export VIBESIM_REMOTE_CONFIG=/raid/kanzhu/ServingStudio/ServingStudioSim/remote.yaml
start=$(date +%s); echo "start $(date -u +%T)"
uv run --no-sync python -m launcher logs/20261203_27_trace_steady/*.yaml --no-analyze --remote pakuchi
echo "rc=$? elapsed=$(( $(date +%s) - start ))s end $(date -u +%T)"
