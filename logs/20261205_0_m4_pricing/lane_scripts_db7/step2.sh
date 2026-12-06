set -euxo pipefail
source /raid/kanzhu/ServingStudio/.env
export M4_PRICING_DB=/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/db7
cd /raid/kanzhu/ServingStudio/wt-m4-pricing
uptime
M4_POOL=8 bash $PWD/logs/20261204_method/step2/wave.sh all $PWD/logs/20261204_method/step2/presets/*.yaml
logs/20261204_method/step1/runtime/.venv/bin/python logs/20261204_method/step2/reserve.py
M4_POOL=8 bash $PWD/logs/20261204_method/step2/wave.sh reserve $PWD/logs/20261204_method/step2/reserve_presets/*.yaml
bash logs/20261204_method/step2/analyze.sh
echo LANE_DONE
