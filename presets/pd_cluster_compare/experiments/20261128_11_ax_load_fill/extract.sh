#!/bin/bash
# Rows for the 180 load-fill runs -> rows_mega.jsonl / rows_off.jsonl (AgentX window 15-60 min).
R=../20261128_7_ax_pd_ratio/rows.py; PY=/raid/kanzhu/ServingStudio/ServingStudioSim/.venv/bin/python
for tag in mega off; do
  m=$([ $tag = mega ] && echo 1 || echo 0); o=rows_$tag.jsonl; : > $o
  x(){ $PY $R agentx $m 15 60 "$1" "${@:2}" >> $o; }
  x 'colo_dp{mbt}' runs/$tag/colo_dp_lo/* runs/$tag/colo_dp_hi/* &
  x 'dp4x2_{mbt}' runs/$tag/dp4x2/* &
  x 'lcp_{mbt}' runs/$tag/lcp/* &
  [ -d runs/$tag/dsacp ] && x 'dsacp_8192' runs/$tag/dsacp/* &
  x 'pd44_dpp{mbt}' runs/$tag/dpp/* &
  x 'pd44' runs/$tag/pd44/* &
  x 'pd1616' runs/$tag/pd1616/* &
  x 'pd1620' runs/$tag/pd1620/* &
  [ -d runs/$tag/phase ] && x 'phase' runs/$tag/phase/* &
  for g in 32 36 40; do x '{shape}' runs/$tag/ratio_g$g/* & done
  wait
done
wc -l rows_*.jsonl
