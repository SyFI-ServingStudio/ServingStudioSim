#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
while [ ! -f work/compile.exit ]; do sleep 2; done
test "$(cat work/compile.exit)" = 0
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec ../step1/runtime_pp/.venv/bin/python observe.py
