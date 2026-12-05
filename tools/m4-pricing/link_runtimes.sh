#!/bin/bash
# Link the frozen, untracked study runtimes of wt-m4-method into this tree so the
# study scripts run here unchanged (they find runtimes next to themselves).
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd); src=${1:-/raid/kanzhu/ServingStudio/wt-m4-method}
for rt in step1/runtime step1/runtime_pp step1/runtime_cp step1/runtime_wide step2/runtime; do
  d=logs/20261204_method/$rt
  [ -e "$here/$d" ] || ln -s "$src/$d" "$here/$d"
done
