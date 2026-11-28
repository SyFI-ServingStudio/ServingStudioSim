#!/bin/bash
# Usage: sbatch [--time=..] run_capture.sbatch <mode> <out-subdir> [capture.py args...]
#SBATCH --job-name=glm53-topk
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=00:55:00
#SBATCH --output=/scratch/kanzhu/glm53-topk/slurm-%j.out
set -euo pipefail
MODE=$1; SUB=$2; shift 2
IMAGE=vibesim-profiler-vllm:7985875755474f91
W=/scratch/kanzhu/glm53-topk
TOOLS=/raid/kanzhu/ServingStudio/wt-glm53-topk/tools/dsa-topk-capture
CACHE=$HOME/.cache/vibesim-profiler/vllm-a3a232b8e67f-sm100
MODEL=$(ls -d /raid/hf/hub/models--incoai--GLM-5.3-NVFP4/snapshots/*)
UUIDS=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)
echo "job $SLURM_JOB_ID gpus $UUIDS"
mkdir -p $W/$SUB
NAME=glm53-topk-$SLURM_JOB_ID
trap 'docker rm -f $NAME >/dev/null 2>&1 || true' EXIT
docker run --rm --name $NAME --network none --ipc host --ulimit memlock=-1:-1 \
  --gpus "\"device=$UUIDS\"" --user 0:0 \
  --env CUDA_VISIBLE_DEVICES=$UUIDS --env HOME=/cache/home --env HF_HUB_OFFLINE=1 \
  --env TORCHINDUCTOR_CACHE_DIR=/cache/home/.cache/torchinductor \
  --env VIBESIM_AUTOTUNE=allow --env PYTHONPATH=/tools/hook --env TOPK_CAPTURE_DIR=/w/$SUB \
  ${TOPK_VALIDATE:+--env TOPK_VALIDATE=1} \
  --volume $CACHE:/cache:rw --volume /raid/hf/hub:/raid/hf/hub:ro \
  --volume $W:/w:rw --volume $TOOLS:/tools:ro \
  --entrypoint /usr/bin/python3 $IMAGE /tools/capture.py $MODE --model $MODEL --out /w/$SUB "$@"
