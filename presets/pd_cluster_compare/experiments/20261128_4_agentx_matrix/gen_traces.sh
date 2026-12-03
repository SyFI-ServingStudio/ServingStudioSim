#!/bin/bash
# AgentX full traces for larger concurrencies (same generator/params as agentx_full_c512, recycles scaled 393*c/512).
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
for c in 1024 2048 4096 576 1152 2304 4608; do
  r=$(( (393*c + 511) / 512 ))
  uv run --no-sync python trace/agentx/agentx_to_sessions.py ../old-wt/wt-pd-cluster-workloads/trace/pd_cluster/agentx_graph_062126_256k.json.gz /raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl trace/pd_cluster/agentx_full_c$c.csv --concurrency $c --mode full --warmup-per-lane 1 --recycles $r --accept-rate '[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]' > logs/20261128_4_agentx_matrix/gen_c$c.log 2>&1 &
done
wait; echo GEN_DONE
