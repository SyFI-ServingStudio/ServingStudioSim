#!/bin/bash
set -u
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR="$D/work/gpucache/extensions" TRITON_CACHE_DIR="$D/work/gpucache/triton"
export CUDA_CACHE_PATH="$D/work/gpucache/cuda" XDG_CACHE_HOME="$D/work/gpucache"
export PYTHONPATH=/raid/kanzhu/ServingStudio/wt-m4-pp
rc=0
R=/raid/kanzhu/ServingStudio/wt-dsa-front-a2/.venv/bin/python
"$R" bench_aux.py attention > work/attention.log 2>&1 || rc=1
bash bench.sh bench_aux.py index > work/index.log 2>&1 || rc=1
bash bench.sh bench_aux.py draft > work/draft.log 2>&1 || rc=1
bash bench.sh bench_gemm.py > work/gemm.log 2>&1 || rc=1
exit "$rc"
