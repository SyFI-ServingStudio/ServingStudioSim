#!/bin/bash
# Build a frozen study runtime's simulator with the MegaMoE rig key
# (mega_moe_rig.patch, = commit ae1e2902) without touching the source runtime.
# Needed only where a run has an EP group wider than 8 (the NVL72 scale study);
# for EP <= 8 the patch does not change any key or price.
# usage: patch_runtime.sh <frozen runtime dir> <output dir> [extra study patch ...]
# Result: <output dir>/target/release/simulator; run it with cwd=<frozen runtime dir>.
set -euo pipefail
src=$(realpath "$1"); dst=$2; shift 2; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$dst"; dst=$(realpath "$dst")
rsync -a --delete --exclude=/target --exclude=/.venv --exclude=/logs --exclude=/profiling/profile_db "$src/" "$dst/src/"
patch -d "$dst/src" -p1 --forward < "$here/mega_moe_rig.patch"
for extra in "$@"; do patch -d "$dst/src" -p1 --forward < "$(realpath "$extra")"; done
cd "$dst/src"
export VIRTUAL_ENV="$src/.venv" PYO3_PYTHON="$src/.venv/bin/python" CARGO_TARGET_DIR="$dst/target"
uv run --no-sync --active cargo build --release --bin simulator -j 16
echo "$dst/target/release/simulator"
