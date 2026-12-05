set -euxo pipefail
cd /raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261204_method/ideal
export M4_PRICING_DB=/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/db7 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../step1/runtime_pp/.venv/bin/python
$py select_points.py
$py observe.py
$py price_runs.py decode
for s in report.py verify.py; do $py $s; done
echo LANE_DONE
