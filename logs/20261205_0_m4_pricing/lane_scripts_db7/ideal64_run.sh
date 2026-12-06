set -euxo pipefail
cd /raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261204_method/ideal64
export M4_PRICING_DB=/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/db7 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../step1/runtime_pp/.venv/bin/python
$py evidence.py
OBS_WORKERS=12 $py observe.py
$py observe.py --verify-existing
PRICE_WORKERS=8 $py price_runs.py --once
$py evidence.py
$py summarize.py --closed
$py charts.py
$py report.py
$py verify.py
echo LANE_DONE
