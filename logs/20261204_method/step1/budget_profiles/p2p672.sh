#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../../../../../.env"
repo=/raid/kanzhu/ServingStudio/wt-m4-pp
export VIBESIM_PROFILE_IMAGES='{"default_env":"vibesim-profiler-default:1d164b041d4e8891"}'
cd "$repo/tmp/pp/p2p-src"
uv run --no-sync --project "$repo" python -m profiling fill --work "$d/p2p672-work.json" --output-dir "$d/receipt672" --db "$d/measured672"
