#!/bin/bash
# Rows for 20261203_28_agentx_rerun (MegaMoE on). Windows: v3.1 60-210 min, AgentX 60-180 min. Only completed runs.
R=../20261128_7_ax_pd_ratio/rows.py; PY=/raid/kanzhu/ServingStudio/ServingStudioSim/.venv/bin/python
done_dirs(){ for d in "$@"; do [ -f $d/.complete ] && echo $d; done; }
x(){ local tr=$1 tmpl=$2; shift 2; local ds=$(done_dirs "$@"); [ -n "$ds" ] && $PY $R $tr 1 $([ $tr = v31 ] && echo "60 210" || echo "60 180") "$tmpl" $ds; }
: > rows.jsonl
for t in agentx; do
  mkdir -p part; i=0; for g in "colo_dp{mbt}|runs/colo/$t/c*_mbt* runs/colo/$t/dp8_c*" "dp4x2_{mbt}|runs/colo/$t/dp4x2_*" "lcp_{mbt}|runs/colo/$t/layercp_*" "dsacp_8192|runs/colo/$t/dsacp_*" "phase|runs/colo/$t/phase_*" "pd44_dpp{mbt}|runs/dpp/$t/mbt*"; do i=$((i+1)); x $t "${g%%|*}" ${g#*|} > part/$i.jsonl 2>part/$i.err & done; for d in runs/pd_ep4/$t/p* runs/pd_dp8/$t/p*; do i=$((i+1)); tm='{shape}'; [[ $d == *pd_dp8* ]] && tm='{shape}_dp8'; x $t "$tm" $d > part/$i.jsonl 2>part/$i.err & done; wait; cat part/*.jsonl > rows.jsonl; cat part/*.err > rows.err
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
