#!/bin/bash
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
E=logs/20261128_13_v31_ratio
uv run python -m launcher $E/*.yaml --cache-report 2>&1 | grep -E '^total' | sort | uniq -c
uv run python -m launcher $E/*.yaml --no-analyze > $E/launch.log 2>&1
echo "launch rc=$?"
