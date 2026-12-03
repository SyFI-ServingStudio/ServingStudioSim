#!/bin/bash
# AgentX full traces for the extra loads (96/112/160/192 per GPU x 8/32/36/40 GPUs); same generator/params, recycles 393*c/512.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
for c in 768 896 1536 3072 3456 3584 3840 4032 4480 5760 6144 6400 6912 7680 ; do
  r=$(( (393*c + 511) / 512 ))
  nice -n 10 uv run --no-sync python trace/agentx/agentx_to_sessions.py ../old-wt/wt-pd-cluster-workloads/trace/pd_cluster/agentx_graph_062126_256k.json.gz /raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl trace/pd_cluster/agentx_full_c$c.csv --concurrency $c --mode full --warmup-per-lane 1 --recycles $r --accept-rate '[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]' > logs/20261128_11_ax_load_fill/gen_c$c.log 2>&1 &
done
wait; echo GEN_DONE
