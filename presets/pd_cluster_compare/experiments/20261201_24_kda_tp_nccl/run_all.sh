#!/bin/bash
# old = pd-cluster HEAD 975bee01 (wt-pd-cluster, profile.db copy before the NCCL merge); new = kda-tp-nccl (wt-kda-tp-nccl).
L=/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261201_24_kda_tp_nccl
(cd /raid/kanzhu/ServingStudio/wt-pd-cluster && for s in tp1 tp2 tp4 tp8 cp; do VIBESIM_PROFILE_DB=$L/profile_before_merge.db uv run python -m launcher timing-predict $L/old_kda_$s.json --no-gpu --analyzer-essential-only > $L/old/run_$s.log 2>&1; echo "old $s EXIT=$?" >> $L/done.log; done) &
(cd /raid/kanzhu/ServingStudio/wt-kda-tp-nccl && for s in tp1 tp2 tp4 tp8 cp; do uv run python -m launcher timing-predict $L/new_kda_$s.json --no-gpu --analyzer-essential-only > $L/new/run_$s.log 2>&1; echo "new $s EXIT=$?" >> $L/done.log; done) &
wait; echo ALLDONE >> $L/done.log
