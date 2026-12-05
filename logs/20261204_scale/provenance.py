"""Pin external study inputs which are deliberately not copied into Git."""
from prepare import D,R,S
import hashlib,json,subprocess
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
X=R.parent/'m4-explore/x-megamoe'
paths=[S/'reduce.py',S/'prepare.py',S/'points.csv',S/'chart.umd.js',S/'step_by_batch.csv',
    S/'agentx_trace.json',S/'v31_trace.json',X/'results/b200/db/mega_moe.db',X/'work/b200.json',X/'fill.sh',
    X/'sim/profiling/runners/moe/mega_moe_deepgemm.py',X/'sim/profiling/profilers/cupti_kernel_profiler.py',
    R/'target/release/simulator',R.parent/'wt-minimax-m4/tmp/m4.pdf']
paths+=sorted((S/'traces').glob('*full*csv'))
import sys;sys.path.insert(0,str(R/'tools/m4-pricing'))
from m4_pricing import profile_db
from pathlib import Path
paths+=sorted(Path(profile_db(R)).glob('*.db'))  # the pricing DB these runs read
for p in [D/'gpu/db/mega_moe.db',D/'overlap_raw.csv',D/'kernel_curves.csv',D/'busiest_curves.csv',D/'busiest_gpu/db/mega_moe.db',D/'busiest_work.json',D/'busiest_shapes.csv',S.parent/'step1/runtime/target/release/simulator']:
    if p.is_file():paths.append(p)
(D/'provenance.json').write_text(json.dumps({str(p):sha(p) for p in paths},indent=2)+'\n')
