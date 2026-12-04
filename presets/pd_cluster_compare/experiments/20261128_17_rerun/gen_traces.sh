#!/bin/bash
# AgentX long traces for 3 h runs: same generator/params as agentx_full_c*, 4x recycles (4*ceil(393*c/512)).
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
E=logs/20261128_17_rerun; mkdir -p $E/gen
for c in $(cat $E/traces_needed.txt); do
  r=$(( 4 * ((393*c + 511) / 512) ))
  nice -n 10 uv run --no-sync python trace/agentx/agentx_to_sessions.py ../old-wt/wt-pd-cluster-workloads/trace/pd_cluster/agentx_graph_062126_256k.json.gz /raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl trace/pd_cluster/agentx_long_c$c.csv --concurrency $c --mode full --warmup-per-lane 1 --recycles $r --accept-rate '[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]' > $E/gen/c$c.log 2>&1 &
done
wait; echo GEN_DONE
