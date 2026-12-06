# Clear db5 run markers/reductions in the in-tree scale run dirs so replay.py --in-place and the
# reducers redo every coordinate on db6. db5 versions stay in git (154c9e70); raw is in db5_archive.
set -eu
cd /raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261204_scale
n=0
tail -n +2 run_manifest.csv | while IFS=, read role curve trace run rest; do
  d=$curve/$trace/$run; [ -d "$d" ] || continue
  rm -rf "$d"/success "$d"/failure "$d"/summary.json "$d"/stdout.log "$d"/error.json "$d"/metrics.json "$d"/batch.csv \
         "$d"/collect_error.txt "$d"/host_memory.json "$d"/.work.lock "$d"/prefill_metrics.json "$d"/interrupted_* "$d"/payloads "$d"/reports
  if [ -L "$d/raw" ]; then rm "$d/raw"; fi
done
rm -rf coverage_runs grid_checks rank_all_steps /scratch/kanzhu/m4_rerun_20261205/scale/raw/*
echo CLEARED
