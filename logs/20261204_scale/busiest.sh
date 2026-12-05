#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
exec bash "$D/../../../m4-explore/x-megamoe/fill.sh" b200 "$D/busiest_work.json" "$D/busiest_gpu"
