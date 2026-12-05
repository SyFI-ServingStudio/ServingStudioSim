set -euo pipefail
source ../.env
d=logs/20261204_tiered_trace
while [[ ! -f $d/low.exit ]]; do sleep 10; done
[[ $(cat "$d/low.exit") == 0 ]]
for step in 1 2 3; do
    uv run python "$d/advance.py" "$step" > "$d/step$step.list"
    mapfile -t presets < "$d/step$step.list"
    if [[ ${#presets[@]} -gt 0 ]]; then
        bash "$d/wave.sh" "step$step" "${presets[@]}" > "$d/step$step.log" 2>&1
    fi
done
