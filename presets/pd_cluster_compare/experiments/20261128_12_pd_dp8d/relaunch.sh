#!/bin/bash
# Relaunch after /raid filled up (2026-11-28 ~16:45 UTC killed the first launch at 33/40 AgentX runs). Completed runs are skipped.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
uv run python -m launcher logs/20261128_12_pd_dp8d/*.yaml --no-analyze > logs/20261128_12_pd_dp8d/launch2.log 2>&1; echo "dp8d rc=$?"
