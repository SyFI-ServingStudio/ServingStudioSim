#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
X=$D/../../../m4-explore/x-megamoe
cd "$X"
exec podman run --rm --ipc host -v "$D:/study" -w /study -v "$PWD/cache:/cache" -v "$PWD/sim/profiling:/opt/vibesim/profiling:ro" -e HOME=/cache/home -e MOESIM_CUPTI_BUILD_DIR=/cache/cupti -e MAX_JOBS=4 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e TORCH_EXTENSIONS_DIR=/cache/extensions --entrypoint /bin/bash localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe -ec 'python overlap.py'
