#!/usr/bin/env bash
# Run inside the designated 8-GPU allocation, with a writable scratch runner
# snapshot for cold replays of the existing MNNVL hidden-state collectives.
# Pass b300 to consume the B300 work files on a B300 host.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
gpu=${1:-b200}
case "$gpu" in b200|b300) ;; *) echo "expected b200 or b300" >&2; exit 2 ;; esac
if [[ -f "$repo/../.env" ]]; then source "$repo/../.env"; fi
run=$repo/logs/20261204_cp_prefill/collective
out=$run
if [[ $gpu == b300 ]]; then out=$run/b300; fi
snapshot=$repo/tmp/cp-prefill/collective/$gpu/src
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
if [[ -z ${VIBESIM_PROFILE_IMAGES:-} ]]; then export VIBESIM_PROFILE_IMAGES='{"vllm_env":"vibesim-profiler-vllm:7fa5e1bfdafe6111"}'; fi
uv run --project "$repo" --no-sync python -m launcher kernel-profile fill \
    --work "$run/$gpu-work.json" --output-dir "$out/output" --db "$out/db"
uv run --project "$repo" --no-sync python -m launcher kernel-profile fill \
    --work "$run/$gpu-large-hidden.json" --output-dir "$out/output-large" --db "$out/db"
