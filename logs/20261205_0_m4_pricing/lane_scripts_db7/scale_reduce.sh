set -euxo pipefail
source /raid/kanzhu/ServingStudio/.env
export M4_PRICING_DB=/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/20261205_0_m4_pricing/db7 M4_SCALE_RAW_ROOT=/scratch/kanzhu/m4_rerun_20261205/scale/raw OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /raid/kanzhu/ServingStudio/wt-m4-pricing
d=logs/20261204_scale
uv run --frozen python $d/collect.py --once
# baseline / fixed_ep8 / corrected_fit are not in collect.py's family list: same reducers, by hand
(cd $d && uv run --frozen python -c "
import collect as C
C.families=['baseline','fixed_ep8','corrected_fit']
ts=list(C.todo()); print('extra families', len(ts))
for p in ts: C.collect(p)
")
uv run --frozen python $d/coverage.py --once
uv run --frozen python $d/grid_audit.py --once
uv run --frozen python $d/check_baseline.py
bash $d/refresh.sh
uv run --frozen python $d/fit_export.py
uv run --frozen python $d/provenance.py
