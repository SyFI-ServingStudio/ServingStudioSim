#!/bin/bash
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
E=logs/20261128_16_kvfix
bash $E/gen_traces.sh > $E/gen.log 2>&1
uv run python -m launcher $E/*.yaml --cache-report 2>&1 | grep -E '^total' | sort | uniq -c
uv run python -m launcher $E/*.yaml --no-analyze > $E/launch.log 2>&1
echo "launch rc=$?"
