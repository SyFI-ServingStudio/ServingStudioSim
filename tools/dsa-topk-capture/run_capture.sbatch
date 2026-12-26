#!/bin/bash
# Usage: DSA_TOPK_WORK=<work dir> MODEL=<GLM-5.3-NVFP4 snapshot dir> \
#   sbatch --output=<work dir>/slurm-%j.out [--time=..] run_capture.sbatch <mode> <out-subdir> [capture.py args...]
# Submit from the repo root (the tools are mounted from there).
#SBATCH --job-name=glm53-topk
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=00:55:00
set -euo pipefail
MODE=$1; SUB=$2; shift 2
IMAGE=vibesim-profiler-vllm:7985875755474f91
W=${DSA_TOPK_WORK:?set DSA_TOPK_WORK to the capture work dir}
TOOLS=$SLURM_SUBMIT_DIR/tools/dsa-topk-capture
CACHE=$HOME/.cache/vibesim-profiler/vllm-a3a232b8e67f-sm100
MODEL=${MODEL:?set MODEL to the GLM-5.3-NVFP4 snapshot dir}
HF_HUB=$(dirname "$(dirname "$(dirname "$MODEL")")")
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
  --volume $CACHE:/cache:rw --volume $HF_HUB:$HF_HUB:ro \
  --volume $W:/w:rw --volume $TOOLS:/tools:ro \
  --entrypoint /usr/bin/python3 $IMAGE /tools/capture.py $MODE --model $MODEL --out /w/$SUB "$@"
