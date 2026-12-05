#!/bin/bash
# Build per-runtime DB copies (frozen study DB + borrowed MegaMoE rows) and run the 4 impact sims with
# the same frozen binaries the uniform originals used. CPU only.
set -eu
source /raid/kanzhu/ServingStudio/.env
M=/raid/kanzhu/ServingStudio/wt-m4-method/logs/20261204_method
E=/raid/kanzhu/ServingStudio/wt-m4-routing/logs/20261205_0_m4_borrowed_routing
FILLS="$E/fill/ep8_core/db $E/fill/ep1_core/db"
mkdir -p $E/db
mkdb(){ # runtime_dir name
  local rt=$1 out=$E/db/$2 cur
  [ -f $out/.done ] && return 0
  rm -rf $out $out.*; cur=$rt/profiling/profile_db; i=0
  for f in $FILLS; do
    [ -d $f ] || continue; i=$((i+1))
    (cd $rt && uv run --frozen python -m launcher kernel-profile merge-db $cur $f --output $out.$i --json > $out.$i.log 2>&1)
    cur=$out.$i
  done
  mv $cur $out; touch $out/.done
}
mkdb $M/step2/runtime step2
mkdb $M/step1/runtime step1
mkdb $M/step1/runtime_pp step1_pp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=1 SERVINGSTUDIO_NO_GPU=1
(cd $M/step2/runtime && VIBESIM_PROFILE_DB=$E/db/step2 uv run --frozen python -m launcher $E/presets/step2_owner_g8_full_k8_c64_borrowed.yaml --no-analyze --no-gpu --no-plot > $E/runs/step2_owner.log 2>&1; echo owner $?) &
(cd $M/step2/runtime && VIBESIM_PROFILE_DB=$E/db/step2 uv run --frozen python -m launcher $E/presets/step2_tp8_full_k8_c4_borrowed.yaml --no-analyze --no-gpu --no-plot > $E/runs/step2_tp8.log 2>&1; echo tp8 $?) &
s1(){ # runtime name db
  (cd $M/step1/$1 && .venv/bin/python /raid/kanzhu/ServingStudio/wt-m4-routing/tools/m4-routing/run_frozen.py $M/step1/$1 $E/presets/step1_$2_borrowed.yaml $E/runs/step1/borrowed/$2 $E/db/$3)
}
s1 runtime agentx_dp8_c1152 step1 &
s1 runtime_pp agentx_pp8_c512 step1_pp &
wait
