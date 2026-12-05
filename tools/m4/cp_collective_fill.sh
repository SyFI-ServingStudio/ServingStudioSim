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

touch "$out/primary.done"

# Exercise all groups at once as a separate validation. Keep the ordinary
# isolated-group profile keys in the production database.
cp "$repo/tools/m4/cp_collective_groups.py" profiling/runners/comm/fixed_collective_groups.py
uv run --project "$repo" --no-sync python - "$out" "$gpu" <<'PY'
import json
import sys
from pathlib import Path
kind = Path("profiling/kernels/fixed_collective.py")
kind.write_text(kind.read_text().replace(
    'module_name="profiling.runners.comm.fixed_collective"',
    'module_name="profiling.runners.comm.fixed_collective_groups"',
).replace('gpu_count_fn=lambda spec: int(spec["num_gpus"])', 'gpu_count_fn=lambda spec: 8'))
specs = [
    dict(num_gpus=width, fabric="nvlink", operation="all_to_all",
         bytes_per_peer=chunk // 8 * (128 // width) * dim)
    for chunk in (8192, 32768) for width in (2, 4) for dim in (256, 192)
]
out = Path(sys.argv[1]) / "validation"
out.mkdir(parents=True, exist_ok=True)
unit = dict(kernel_kind="fixed_collective", backend="nccl", gpu_name=f"NVIDIA {sys.argv[2].upper()}", specs=specs)
(out / "work.json").write_text(json.dumps(dict(schema_version=1, units=[unit]), indent=2) + "\n")
PY
uv run --project "$repo" --no-sync python -m launcher kernel-profile fill \
    --work "$out/validation/work.json" --output-dir "$out/validation/output" --db "$out/validation/db"
