#!/bin/bash
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
E=logs/20261128_11_ax_load_fill
until grep -q GEN_DONE $E/gen.log 2>/dev/null; do sleep 15; done
uv run python -m launcher $E/*.yaml --dry-run 2>&1 | grep -E '^\[plan\]|invalid|rror'
uv run python -m launcher $E/*.yaml --cache-report 2>&1 | grep -E '^total' | sort | uniq -c
uv run python -m launcher $E/*.yaml --no-analyze > $E/launch.log 2>&1
echo "launch rc=$?"
