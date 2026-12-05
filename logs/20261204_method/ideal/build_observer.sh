#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
r="$d/../step2/runtime"
dst="$d/work/observer"
mkdir -p "$dst"
rsync -a --exclude=/target --exclude=/.venv --exclude=/logs "$r/" "$dst/"
patch -d "$dst" -p1 < "$d/observer.patch"
cd "$dst"
export VIRTUAL_ENV="$(realpath "$r/.venv")"
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
uv run --no-sync --active cargo build --release --bin simulator -j 10
