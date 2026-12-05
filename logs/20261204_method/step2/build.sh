#!/usr/bin/env bash
set -euo pipefail
source ../.env
D=$PWD/logs/20261204_method/step2
S=$D/runtime
mkdir -p "$S"
git archive bf99a0d6 | tar -xC "$S"
git -C ../wt-minimax-m4/alignment/load_generator/req-frontend archive ebe41ac6 | tar -xC "$S/alignment/load_generator/req-frontend"
cd "$S"
patch -p1 <"$D/target-only.patch"
uv sync --frozen
uv run --frozen python -c 'from launcher.exec import cargo_build; assert cargo_build("release", False)'
