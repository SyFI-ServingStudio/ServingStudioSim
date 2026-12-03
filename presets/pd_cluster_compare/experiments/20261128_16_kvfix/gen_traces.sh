#!/bin/bash
# AgentX full traces for the extra loads (16-192 per GPU x 16/24 GPUs (PD DP8-D shapes)); same generator/params, recycles 393*c/512.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
for c in 832 1664 3328 4992 5824 6272 6656 7168 8320 8960 9984 10752 ; do
  r=$(( (393*c + 511) / 512 ))
  nice -n 10 uv run --no-sync python trace/agentx/agentx_to_sessions.py ../old-wt/wt-pd-cluster-workloads/trace/pd_cluster/agentx_graph_062126_256k.json.gz /raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl trace/pd_cluster/agentx_full_c$c.csv --concurrency $c --mode full --warmup-per-lane 1 --recycles $r --accept-rate '[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]' > logs/20261128_16_kvfix/gen_c$c.log 2>&1 &
done
wait; echo GEN_DONE
