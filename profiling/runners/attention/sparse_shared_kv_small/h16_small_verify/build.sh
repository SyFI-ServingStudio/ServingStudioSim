#!/bin/bash
set -eu
cd "$(dirname "$0")"
flags=()
for arch in ${ARCHS:-100a 103a}; do flags+=("-gencode=arch=compute_$arch,code=sm_$arch"); done
if [[ ${TRACE:-0} == 1 ]]; then flags+=(-DTRACE_FINAL); fi
out=${TARGET:-attention.so}
nvcc -std=c++17 -O3 --use_fast_math -lineinfo -Xcompiler=-fPIC --threads 2 -DSTAGE="${STAGE:-4}" "${flags[@]}" --shared attention.cu -o "$out.tmp"
mv "$out.tmp" "$out"
