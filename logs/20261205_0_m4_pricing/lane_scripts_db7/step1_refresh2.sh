set -euxo pipefail
source /raid/kanzhu/ServingStudio/.env
export M4_PRICING_DB=/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/db7 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
W=/raid/kanzhu/ServingStudio/wt-m4-pricing
cd $W/logs/20261204_method/step1
bash refresh.sh
cd $W && logs/20261204_method/step1/runtime/.venv/bin/python tools/m4-pricing/prune_step1.py --apply
echo LANE_DONE
