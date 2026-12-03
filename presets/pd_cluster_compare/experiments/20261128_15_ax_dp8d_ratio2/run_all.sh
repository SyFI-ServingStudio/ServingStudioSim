#!/bin/bash
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
E=logs/20261128_15_ax_dp8d_ratio2
bash $E/gen_traces.sh > $E/gen.log 2>&1
uv run python -m launcher $E/*.yaml --dry-run 2>&1 | grep -E '^\[plan\]|invalid|rror'
uv run python -m launcher $E/*.yaml --cache-report 2>&1 | grep -E '^total' | sort | uniq -c
uv run python -m launcher $E/*.yaml --no-analyze > $E/launch.log 2>&1
echo "launch rc=$?"
