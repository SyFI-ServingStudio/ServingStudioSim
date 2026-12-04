#!/bin/bash
cd /raid/kanzhu/ServingStudio/wt-pd-cluster && set -a && source ../.env && set +a
uv run python -m launcher logs/20261128_13_v31_ratio/*.yaml --no-analyze > logs/20261128_13_v31_ratio/launch2.log 2>&1; echo "ratio rc=$?"
