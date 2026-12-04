#!/bin/bash
# 11_delayer_diag launch: 3 runs, CPU only (--no-gpu --no-analyze), then lite analyze.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster
source ../.env
D=logs/20261127_11_delayer_diag
uv run python -m launcher $D/delay_c1024.yaml --no-gpu --no-analyze > $D/run_c1024.log 2>&1 &
uv run python -m launcher $D/delay_c512.yaml --no-gpu --no-analyze > $D/run_c512.log 2>&1 &
wait
echo LAUNCHDONE > $D/launch.done
ls -d $D/runs/c* | xargs -P 3 -I{} sh -c './target/release/analyze run {} phase-breakdown slo-general --window-start-min 60 --window-end-min 210 > {}/analyze_lite.log 2>&1; echo "{} rc=$?"' > $D/analyze.log 2>&1
echo DONE > $D/analyze.done
