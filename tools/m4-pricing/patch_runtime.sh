#!/bin/bash
# Make a patched copy of a frozen study runtime: the same sources plus the
# m4-pricing simulator changes (runtime_pricing.patch = git diff a9a80d5e..m4-pricing
# over the files of the MegaMoE rig key ae1e2902 and the m4-imbalance merge 589acca9),
# built in place. For EP <= 8 the patch changes no key or price; it adds the
# cost_log column slot_routing_imbalance_ms. The source runtime is not touched.
#
# usage: patch_runtime.sh <frozen runtime dir> <output root>
# The copy lands at <output root>/<step>/<runtime name> (for example
# rt/step1/runtime_pp), so db_name() of the copy equals db_name() of the source
# and the study scripts find it by linking it in place of the frozen runtime
# (link_runtimes.sh). Its .venv is a link to the source's (the patch is Rust-only).
set -euo pipefail
src=$(realpath "$1"); here=$(cd "$(dirname "$0")" && pwd)
dst=$(realpath -m "$2")/$(basename "$(dirname "$src")")/$(basename "$src")
mkdir -p "$dst"
rsync -a --delete --exclude=/target --exclude=/.venv --exclude=/profiling/profile_db "$src/" "$dst/"
ln -sfn "$src/.venv" "$dst/.venv"
# The copy's profile_db is its pricing DB, so scripts that read it directly see
# the rows the runs price from (VIBESIM_PROFILE_DB is still set per run).
rm -rf "$dst/profiling/profile_db"
[ -n "${M4_PRICING_DB:-}" ] && ln -s "$M4_PRICING_DB/$(basename "$(dirname "$src")")_$(basename "$src")" "$dst/profiling/profile_db"
patch -d "$dst" -p1 --forward < "$here/runtime_pricing.patch"
cd "$dst"
export VIRTUAL_ENV="$src/.venv" PYO3_PYTHON="$src/.venv/bin/python"
uv run --no-sync --active cargo build --release --bin simulator -j 16
echo "$dst/target/release/simulator"
