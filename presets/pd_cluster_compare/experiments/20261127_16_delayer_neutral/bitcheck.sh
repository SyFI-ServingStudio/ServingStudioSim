#!/bin/bash
# 20-min nodelay c1024 mbt8192 on the neutral build vs 11_delayer_diag/bitcheck_nodelay/new (c70950a3 build, same tree).
cd /raid/kanzhu/ServingStudio/wt-pd-cluster
source ../.env
D=logs/20261127_16_delayer_neutral
uv run python -m launcher $D/bitcheck_nodelay.yaml --no-gpu --no-analyze > $D/bitcheck_nodelay.log 2>&1
uv run python logs/20261127_11_delayer_diag/bitcmp.py logs/20261127_11_delayer_diag/bitcheck_nodelay/new/c1024_mbt8192 $D/bitcheck_nodelay/c1024_mbt8192 > $D/bitcmp.log 2>&1
echo DONE > $D/bitcheck.done
