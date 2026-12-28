#!/bin/bash
#SBATCH --job-name=unison-exec
#SBATCH --gres=gpu:1
#SBATCH --output=logs/program_exec/slurm-%j.log
# [MODES=layer] [RUN_ARGS="--iterations 70"] sbatch --time=... [--gres=gpu:N] run.sbatch DIR ...
# DIR: output of `launch export`, needing at least its tp_size GPUs. Smoke test, then timings and
# report; MODES=layer skips smoke (one container start less, but only the first error shows).
# A failing DIR does not stop the others; the exit code is then non-zero.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,uuid,driver_version,clocks.sm,memory.used --format=csv
launch() { .venv/bin/python -m profiling.program_exec.launch "$@"; }
measure() {
    for mode in ${MODES:-smoke layer}; do
        launch run "$1" --mode "$mode" ${RUN_ARGS:-} || return 1
    done
    launch report "$1"
}
failed=()
for directory in "$@"; do
    echo "== $directory $(date +%T)"
    measure "$directory" || failed+=("$directory")
done
echo "== done $(date +%T); failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
