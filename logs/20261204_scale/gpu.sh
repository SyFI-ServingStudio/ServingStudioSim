#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
X=$D/../../../m4-explore/x-megamoe
exec bash "$X/fill.sh" b200 "$D/gpu_work.json" "$D/gpu"
