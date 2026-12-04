#!/bin/bash
# 16_delayer_neutral launch (neutral kv_blocked ranks): DP-DP 8 runs + CP-CP 4 runs, CPU only, then lite analyze 60-210 min.
cd /raid/kanzhu/ServingStudio/wt-pd-cluster
source ../.env
D=logs/20261127_16_delayer_neutral
uv run python -m launcher $D/dpdp.yaml --no-gpu --no-analyze > $D/run_dpdp.log 2>&1 &
sleep 5
uv run python -m launcher $D/cpcp.yaml --no-gpu --no-analyze > $D/run_cpcp.log 2>&1 &
wait
echo LAUNCHDONE > $D/launch.done
ls -d $D/runs/*_c* | xargs -P 6 -I{} sh -c './target/release/analyze run {} phase-breakdown slo-general --window-start-min 60 --window-end-min 210 > {}/analyze_lite.log 2>&1; echo "{} rc=$?"' > $D/analyze.log 2>&1
echo DONE > $D/analyze.done
