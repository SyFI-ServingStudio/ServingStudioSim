#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
r="$d/../step1/runtime_pp"
dst="$d/work/pricer"
mkdir -p "$dst"
rsync -a --exclude=/target --exclude=/.venv --exclude=/logs "$r/" "$dst/"
mkdir -p "$d/work/db"
repo=$(git -C "$d" rev-parse --show-toplevel)
git -C "$repo" archive 8eaab6c6:profiling/profile_db | tar -x -C "$d/work/db"
ln -sfn "$(realpath "$r/model")" "$d/work/model"
patch -d "$dst" -p1 < "$d/pricing.patch"
cd "$dst"
export VIRTUAL_ENV="$(realpath "$r/.venv")"
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
export CARGO_TARGET_DIR="$d/work/build-pricer"
uv run --no-sync --active cargo build --release --bin simulator -j 10
