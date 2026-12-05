#!/bin/bash
set -eu
: "${SLURM_JOB_ID:?use m4pool/run1.sh}"
D=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$D/work/gpucache"
image=${IDEAL64_PROFILE_IMAGE:-localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe}
uuid=$(/raid/kanzhu/ServingStudio/wt-m4-indexer/.venv/bin/python -c 'import torch; print("GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-"))')
exec podman run --rm --gpus all --ipc host -v "$D:/study" -w /study \
 -v /raid/kanzhu/ServingStudio/wt-m4-pp/profiling:/opt/vibesim/profiling:ro \
 -e CUDA_VISIBLE_DEVICES="$uuid" -e PYTHONPATH=/opt/deepinfer:/opt/vibesim -e TORCH_EXTENSIONS_DIR=/study/work/gpucache/extensions -e HOME=/study/work/gpucache -e PYTHONDONTWRITEBYTECODE=1 \
 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e MAX_JOBS=4 \
 --entrypoint /bin/bash "$image" -ec 'exec python "$@"' bash "$@"
