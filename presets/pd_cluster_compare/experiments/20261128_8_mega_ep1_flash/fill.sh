#!/bin/bash
# srun -p main --gres=gpu:4 -t 30 <this>: mega_moe deepgemm_nvfp4_sm100, GLM-5.3-Flash shape (4096/2048/288/top8, bf16 shared):
# EP1: 22 token sizes x {uniform, skewed (GLM-5.2 histogram shape resampled to 288 slots)}; EP4: the 23 measured 8192-token
# (busiest-rank, fill) shapes scaled to 12288/16384/24576/32768 (DP prefill mbt16384 was extrapolated). Separate DB.
set -uo pipefail
cd /raid/kanzhu/ServingStudio/wt-pd-cluster
source /raid/kanzhu/ServingStudio/.env
L=logs/20261128_8_mega_ep1_flash
cp profiling/profile.db $L/fill.db
nvidia-smi --query-gpu=index,name,memory.used --format=csv
echo "fill start $(date +%T)"
timeout 25m uv run python -m launcher kernel-profile fill --work $L/work.json --output-dir $L/fill --db $L/fill.db
echo "fill rc=$? $(date +%T)"
