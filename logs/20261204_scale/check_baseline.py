import json,csv
from pathlib import Path
from prepare import D,S
# The Step 2 rerun in this tree (same pricing DB and routing), not the frozen one in S.
ref={(r['trace'],r['layout'],r['k'],r['concurrency']):r for r in csv.DictReader((D.parent/'20261204_method/step2/points.csv').open()) if r['cohort']=='full'}
errors={}
for p in (D/'baseline').glob('*/*/metrics.json'):
    r=json.loads(p.read_text()); key=(r['trace'],r['layout'],str(r['k']),str(r['concurrency']))
    for metric in ['user_tok_s','req_s_gpu','out_tok_s_gpu','logical_tok_s_gpu','ttft_p90_ms','usd_1k_req']:
        delta=abs(float(ref[key][metric])-r[metric]);errors[metric]=max(errors.get(metric,0),delta)
n=len(list((D/'baseline').glob('*/*/metrics.json')))
assert n==16 and max(errors.values())<1e-8,(n,errors)
(D/'baseline_check.json').write_text(json.dumps(dict(runs=n,max_absolute_error=errors),indent=2)+'\n')
