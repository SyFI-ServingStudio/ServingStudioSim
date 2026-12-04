#!/bin/bash
# Dedicated per-concurrency AgentX traces (mid-trajectory snapshot lanes, as agentx_long_c*) with 16x recycles
# (agentx_long had 4x and ran out at <=64/GPU before 180 min). Only the N the steady-state check needs.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
for c in 256 512 1024 1536 2560 3840 5120 2816 4224; do
  r=$(( 16 * ((393*c + 511) / 512) ))
  nice -n 10 uv run --no-sync python trace/agentx/agentx_to_sessions.py ../old-wt/wt-pd-cluster-workloads/trace/pd_cluster/agentx_graph_062126_256k.json.gz /raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl trace/pd_cluster/agentx_x16_c$c.csv --concurrency $c --mode full --warmup-per-lane 1 --recycles $r --accept-rate '[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]' > logs/20261203_27_trace_steady/gen_c$c.log 2>&1 &
done
wait; echo GEN_DONE
