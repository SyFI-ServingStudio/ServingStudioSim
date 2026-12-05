#!/bin/bash
# Build the frozen study from source in an empty study runtime directory.
set -euo pipefail
cd "$(dirname "$0")"
source ../../../../.env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bootstrap.py runtime
python3 owner_patch.py
bash build.sh runtime
py=runtime/.venv/bin/python
python3 bootstrap.py runtime_pp --upstream fff9587d
python3 pp_update.py 32985502
(cd runtime_pp && patch -p1 -i ../ideal_single_stage.patch)
bash build.sh runtime_pp
for shard in measured672 measured_pp16 measured_extra; do "$py" budget_profiles/import_rows.py "$shard"; done
"$py" cp_setup.py a3265330
"$py" cp_setup.py 54d83658 a3265330
"$py" cp_setup.py be15009c 54d83658
bash build.sh runtime_cp
"$py" wide_setup.py
bash build.sh runtime_wide
for shard in measured_pp16 measured_extra; do "$py" budget_profiles/import_rows.py "$shard" runtime_wide; done
"$py" wide_pricing.py
"$py" ideal_pricing.py
"$py" - <<'PY'
import json
from pathlib import Path
for name,v in json.loads(Path('budget_contracts.json').read_text()).items():
    dst=Path('budget_preflight')/name;dst.mkdir(parents=True,exist_ok=True)
    (dst/'selected.json').write_text(json.dumps(v))
PY
