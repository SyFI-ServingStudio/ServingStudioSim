#!/bin/bash
# Rows for 20261128_17_rerun (MegaMoE on). Windows: v3.1 60-210 min, AgentX 60-180 min. Only completed runs.
R=../20261128_7_ax_pd_ratio/rows.py; PY=/raid/kanzhu/ServingStudio/ServingStudioSim/.venv/bin/python
done_dirs(){ for d in "$@"; do [ -f $d/.complete ] && echo $d; done; }
x(){ local tr=$1 tmpl=$2; shift 2; local ds=$(done_dirs "$@"); [ -n "$ds" ] && $PY $R $tr 1 $([ $tr = v31 ] && echo "60 210" || echo "60 180") "$tmpl" $ds; }
: > rows.jsonl
for t in v31 agentx; do
  { x $t 'colo_dp{mbt}' runs/colo/$t/c*_mbt* runs/colo/$t/dp8_c* ; x $t 'dp4x2_{mbt}' runs/colo/$t/dp4x2_* ; x $t 'lcp_{mbt}' runs/colo/$t/layercp_* ; x $t 'dsacp_8192' runs/colo/$t/dsacp_* ; x $t 'phase' runs/colo/$t/phase_* ; x $t 'pd44_dpp{mbt}' runs/dpp/$t/mbt* ; x $t '{shape}' runs/pd_ep4/$t/p* ; x $t '{shape}_dp8' runs/pd_dp8/$t/p* ; } >> rows.jsonl 2>>rows.err
done
python3 - <<'PY'
import json,re
rows=[json.loads(l) for l in open('rows.jsonl')]
for r in rows:
    o=r['opt']; m=re.fullmatch(r'p(\d+)d(\d+)(_dp8)?',o)
    if m: r['opt']=f"pd{m[1]}{m[2]}"+("_dp8" if m[3] else "")
    if r['opt']=='phase': r.pop('mega',None)
open('rows.jsonl','w').write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
import collections; print(len(rows), collections.Counter((r['trace'],r['opt'][:6]) for r in rows).most_common(40))
PY
