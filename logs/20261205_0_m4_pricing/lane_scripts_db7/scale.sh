set -euxo pipefail
source /raid/kanzhu/ServingStudio/.env
export M4_PRICING_DB=/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/db7 M4_SCALE_RAW_ROOT=/scratch/kanzhu/m4_rerun_20261205/scale/raw OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /raid/kanzhu/ServingStudio/wt-m4-pricing
uptime
bash /scratch/kanzhu/m4_rerun_20261205/scale/clear_db5.sh
M4_POOL=12 .venv/bin/python logs/20261204_scale/replay.py --in-place
echo REPLAY_DONE
bash /scratch/kanzhu/m4_rerun_20261205/db7/scale_reduce.sh
echo LANE_DONE
