#!/usr/bin/env bash
set -euo pipefail
source ../.env
D=$PWD/logs/20261204_method/step2
# Run after step0's turn-zero AgentX replay has finished writing.
test -s "$D/../step0/agentx.json"
(cd "$D/runtime" && uv run --frozen python "$D/prepare.py")
bash "$D/wave.sh" all "$D"/presets/*k*.yaml
(cd "$D/runtime" && uv run --frozen python "$D/reserve.py")
bash "$D/wave.sh" reserve "$D"/reserve_presets/*.yaml
