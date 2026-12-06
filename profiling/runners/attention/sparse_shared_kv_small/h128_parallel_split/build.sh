#!/bin/bash
set -eu
cd "$(dirname "$0")"
nvcc -O3 -lineinfo -Xcompiler=-fPIC -gencode arch=compute_100a,code=sm_100a -gencode arch=compute_103a,code=sm_103a --shared merge.cu -o merge.so.tmp
mv merge.so.tmp merge.so
