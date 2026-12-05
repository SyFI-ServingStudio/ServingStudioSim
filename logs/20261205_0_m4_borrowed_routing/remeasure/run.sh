#!/bin/bash
set -u
W=/raid/kanzhu/ServingStudio/wt-m4-routing; E=$W/logs/20261205_0_m4_borrowed_routing/remeasure
cd $W; source ../.env
export VIBESIM_PROFILE_IMAGES='{"default_env":"vibesim-profiler-default:1d164b041d4e8891","deepinfer_env":"localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe","deepinfer_wide_moe_env":"localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe"}'
uptime; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
for rep in 1 2 3; do for set in borrowed_dips uniform_8192; do
  uv run --no-sync python -m launcher kernel-profile run mega_moe --backend deepgemm_sm100 --gpu-name "NVIDIA B200" --specs $E/$set.json --fresh --output-dir $E/out/${set}_r$rep --json > $E/${set}_r$rep.json 2> $E/${set}_r$rep.err; echo "$set r$rep rc=$?"
done; done
uptime
