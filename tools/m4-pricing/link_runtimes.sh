#!/bin/bash
# Link the study runtimes into this tree so the study scripts run here unchanged
# (they find runtimes next to themselves). With M4_PRICING_RT set, the links point
# at the patched copies patch_runtime.sh built under it; otherwise at the frozen,
# untracked runtimes of wt-m4-method.
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd); src=${1:-/raid/kanzhu/ServingStudio/wt-m4-method}
for rt in step1/runtime step1/runtime_pp step1/runtime_cp step1/runtime_wide step2/runtime; do
  d=logs/20261204_method/$rt
  target=$src/$d
  [ -n "${M4_PRICING_RT:-}" ] && target=$M4_PRICING_RT/$rt
  test -d "$target"
  ln -sfn "$target" "$here/$d"
done
