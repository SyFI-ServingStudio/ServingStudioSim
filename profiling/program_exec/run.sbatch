#!/bin/bash
#SBATCH --job-name=unison-exec
#SBATCH --gres=gpu:1
#SBATCH --output=logs/program_exec/slurm-%j.log
# 用法：[MODES=layer] [RUN_ARGS="--iterations 70"] sbatch --time=... [--gres=gpu:N] profiling/program_exec/run.sbatch DIR [DIR ...]
# 每个 DIR 是 `launch export` 的输出，卡数至少是它的 tp_size：先冒烟，过了再做计时和对照表。MODES=layer 跳过冒烟
# （省一次容器启动；失败时只看得到第一个错误）。一个失败不挡住其他的，最后退出码非 0。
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
