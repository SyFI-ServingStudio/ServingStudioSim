set -euxo pipefail
source /raid/kanzhu/ServingStudio/.env
export M4_PRICING_DB=/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/db7 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
cd /raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261204_method/step1
uptime
M4_POOL=32 runtime/.venv/bin/python replay_manifest.py
runtime/.venv/bin/python shapes.py tp8 dp8 owner_g4 owner_g8
runtime/.venv/bin/python shapes.py cp8 cp4 cp2 cp1
runtime/.venv/bin/python shapes.py pp8
bash refresh.sh
cd /raid/kanzhu/ServingStudio/wt-m4-pricing && logs/20261204_method/step1/runtime/.venv/bin/python tools/m4-pricing/prune_step1.py --apply
echo LANE_DONE
