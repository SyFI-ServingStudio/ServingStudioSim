#!/bin/bash
# 10_delayer launch: 4 variants x 6 runs, CPU only (--no-gpu --no-analyze).
cd /raid/kanzhu/ServingStudio/wt-pd-cluster
source ../.env
D=logs/20261127_10_delayer
for v in nodelay delay delay_mrr delay_p8; do
  uv run python -m launcher $D/$v.yaml --no-gpu --no-analyze > $D/run_$v.log 2>&1 &
  sleep 5
done
wait
echo ALLDONE > $D/launch.done
