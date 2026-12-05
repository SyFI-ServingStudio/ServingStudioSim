#!/bin/bash
# Measure one work list (borrowed-routing MegaMoE specs) into a fresh per-batch DB, standard profiler path.
# usage: fill.sh <work.json> <name>   (run through /raid/kanzhu/m4pool/run8.sh or run1.sh)
set -eu
W=/raid/kanzhu/ServingStudio/wt-m4-routing
cd $W; source ../.env
work=$1; name=$2; out=$W/logs/20261205_0_m4_borrowed_routing/fill/$name
mkdir -p $out/db
export VIBESIM_PROFILE_IMAGES='{"default_env":"vibesim-profiler-default:1d164b041d4e8891","deepinfer_env":"localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe","deepinfer_wide_moe_env":"localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe","vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111"}'
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
date -u +%T
uv run --no-sync python -m profiling fill --work "$work" --output-dir $out/report --db $out/db
rc=$?; date -u +%T; echo "EXIT $rc"
