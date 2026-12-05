#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source ../.env
D=logs/20261204_scale
uv run --frozen python -c 'from launcher.exec import cargo_build; assert cargo_build("release",False)'
uv run --frozen cargo run --release --example m4_scale_memory > "$D/weights.next"
mv "$D/weights.next" "$D/weights.csv"
