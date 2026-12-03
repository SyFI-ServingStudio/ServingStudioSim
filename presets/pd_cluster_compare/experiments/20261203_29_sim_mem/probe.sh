#!/bin/bash
# Head-to-head, one process at a time: base (HEAD cb8a3cd4) vs new simulator on
# the four 20-min configs. Records wall, peak RssAnon/RssFile (1 s samples via
# rssmon-style loop), process start -> first kernel-build line (startup).
# usage: probe.sh <duration_ms> <tag>
set -u
cd /raid/kanzhu/ServingStudio/wt-sim-mem
DUR=${1:-1200000.0}; TAG=${2:-h2h}
export LD_LIBRARY_PATH="$(uv run --no-sync python -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')"
export PYTHONPATH=$PWD
OUT=logs/20261203_29_sim_mem/$TAG; mkdir -p $OUT
declare -A BIN=([base]=/raid/kanzhu/tmp_simmem_base/target/release/simulator [new]=target/release/simulator)
for name in ${NAMES:-colo_hi_agentx pd_ep4_agentx pd_dp8_agentx pd_dp8_v31}; do
  for which in base new; do
    cfg=$OUT/${name}_${which}.yaml
    sed -e "s/duration_ms: .*/duration_ms: $DUR/" -e "s#log_dir: .*#log_dir: $OUT/$which/$name#" \
      logs/20261203_29_sim_mem/after/$name/raw/run_config.yaml > $cfg
    mkdir -p $OUT/$which/$name
    start=$(date +%s.%N)
    ${BIN[$which]} run $cfg > $OUT/$which/$name.log 2>&1 &
    pid=$!; anon=0; file=0
    while kill -0 $pid 2>/dev/null; do
      a=$(awk '/RssAnon/{print $2}' /proc/$pid/status 2>/dev/null); f=$(awk '/RssFile/{print $2}' /proc/$pid/status 2>/dev/null)
      [ -n "$a" ] && [ "$a" -gt "$anon" ] && anon=$a; [ -n "$f" ] && [ "$f" -gt "$file" ] && file=$f
      sleep 0.5
    done
    wait $pid; rc=$?
    end=$(date +%s.%N)
    echo "$name $which rc=$rc wall=$(echo "$end - $start" | bc) anon_mb=$((anon/1024)) file_mb=$((file/1024)) $(grep -m1 'trace:' $OUT/$which/$name.log | grep -o 'in [0-9.]*s') wall_s=$(python3 -c "import json;print(json.load(open('$OUT/$which/$name/summary.json'))['wall_s'])" 2>/dev/null)" | tee -a $OUT/results.txt
  done
done
