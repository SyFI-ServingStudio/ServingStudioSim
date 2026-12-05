#!/usr/bin/env bash
# Run inside the designated 8-GPU allocation, with a writable scratch runner
# snapshot for cold replays of the existing MNNVL hidden-state collectives.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/../.env"
run=$repo/logs/20261204_cp_prefill/collective
snapshot=$repo/tmp/cp-prefill/collective/src
mkdir -p "$snapshot/profiling"
rsync -a --exclude='profile_db*' --exclude=__pycache__ "$repo/profiling/" "$snapshot/profiling/"
for module in launcher gpu reference_engines; do ln -sfn "$repo/$module" "$snapshot/$module"; done
cd "$snapshot"
uv run --project "$repo" --no-sync python - <<'PY'
from pathlib import Path
runner = Path("profiling/runners/comm/moe_ep_mnnvl_lamport.py")
source = runner.read_text()
start = source.index("def _graph_time_ms(")
end = source.index("def _metrics(", start)
runner.write_text(source[:start] + '''def _graph_time_ms(torch, run_once, bytes_per_call):
    import torch.distributed as dist
    from profiling.runners.comm.fixed_collective import cold_collective_ms

    flush = torch.randint(0, 256, (256 << 20,), device="cuda", dtype=torch.uint8)
    return cold_collective_ms(torch, dist, run_once, flush)


''' + source[end:])
PY
export VIBESIM_PROFILE_IMAGES='{"vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111"}'
uv run --project "$repo" --no-sync python -m launcher kernel-profile fill \
    --work "$run/b200-work.json" --output-dir "$run/output" --db "$run/db"
uv run --project "$repo" --no-sync python -m launcher kernel-profile fill \
    --work "$run/b200-large-hidden.json" --output-dir "$run/output-large" --db "$run/db"
