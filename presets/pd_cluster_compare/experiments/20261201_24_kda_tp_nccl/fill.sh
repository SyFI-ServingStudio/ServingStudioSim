#!/bin/bash
# srun -p main --gres=gpu:$G -t 40 fill.sh $G: nccl_reduce (+ nccl_broadcast for G<8) over the 1 KiB..8 GiB ladder at group size G,
# then single-owner mnnvl_lamport/pull row_all_gather + moe_ep_reduce_scatter at 8192/16384/32768 rows (past the grid edge).
set -uo pipefail
G=$1
cd /raid/kanzhu/ServingStudio/wt-kda-tp-nccl
source /raid/kanzhu/ServingStudio/.env
L=/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261201_24_kda_tp_nccl
cp profiling/profile.db $L/fill_b$G.db
nvidia-smi --query-gpu=index,name,memory.used --format=csv
uv run python -c "import torch; print('torch', torch.__version__, 'nccl', torch.cuda.nccl.version())" 2>&1 | grep -v warning
env | grep ^NCCL || echo "no NCCL_* env set (NCCL_NVLS_ENABLE default)"
echo "fill nccl start $(date +%T)"
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING timeout 25m uv run python -m launcher kernel-profile fill --work $L/work_nccl_b$G.json --output-dir $L/fill_nccl_b$G --db $L/fill_b$G.db > $L/fill_nccl_b${G}_debug.log 2>&1
echo "fill nccl rc=$? $(date +%T)"
grep "^\[fill\]" $L/fill_nccl_b${G}_debug.log; tail -3 $L/fill_nccl_b${G}_debug.log
echo "fill mnnvl start $(date +%T)"
timeout 10m uv run python -m launcher kernel-profile fill --work $L/work_mnnvl_b$G.json --output-dir $L/fill_mnnvl_b$G --db $L/fill_b$G.db
echo "fill mnnvl rc=$? $(date +%T)"
