#!/bin/bash
# One AgentX trace for every concurrency: --concurrency 0 = no mid-trajectory snapshot lanes, every tree starts at turn 0
# in sampler order; 150,000 trees: ~3.4x the 44k that already kept 64/GPU flat; 3 h at any load must not exhaust it (2026-12-03).
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
nice -n 10 uv run --no-sync python trace/agentx/agentx_to_sessions.py ../old-wt/wt-pd-cluster-workloads/trace/pd_cluster/agentx_graph_062126_256k.json.gz /raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl trace/pd_cluster/agentx_turn0_150k.csv --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate '[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]'
echo "gen rc=$?"
