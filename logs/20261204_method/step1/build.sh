#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../../../../.env"
cd "$d/${1:-runtime}"
uv sync --frozen
export PYO3_PYTHON=$PWD/.venv/bin/python
cargo build --release --bin simulator -j 20
