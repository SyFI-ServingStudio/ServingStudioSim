"""Bundle Chart.js and study data into one offline document."""
import csv,json,hashlib
from pathlib import Path
from prepare import D,S
from summarize import summarize
points,cross,knees=summarize()
def clean(r):
    return {k:r.get(k) for k in ('trace','layout','ep','k','concurrency','user_tok_s','req_s_gpu','out_tok_s_gpu','logical_tok_s_gpu','usd_1k_req','gpu_ms_output','avg_batch','avg_step_ms','avg_moe_ms','avg_dense_gemm_ms','avg_attention_ms','avg_indexer_ms','avg_draft_ms','avg_comm_ms','avg_other_ms','ttft_avg_ms','ttft_p90_ms','status','draft_fits','supply_ok','coverage_label','attention_mean_rank_ms','attention_slowest_rank_ms','wait_share_step_pct','between_groups_wait_pct','within_group_wait_pct','max_logged_moe_rows')}
payload=[clean(r) for r in points]
for r in csv.DictReader((S/'points.csv').open()):
    if r['layout']=='owner_g8' and r['cohort']=='full':
        for k,v in list(r.items()):
            try:r[k]=float(v)
            except ValueError:pass
        r.update(ep=8,status='EP8_SIM',draft_fits=r['k']==0 or r['concurrency']<=64,supply_ok=True)
        rk=D/'rank_all_steps/step2'/r['trace']/f"owner_g8_full_k{int(r['k'])}_c{int(r['concurrency'])}.json"
        cv=D/'coverage_runs/step2'/r['trace']/rk.name
        if rk.exists():
            rank=json.loads(rk.read_text())
            r.update(attention_mean_rank_ms=rank['mean_rank_ms'],attention_slowest_rank_ms=rank['slowest_rank_ms'],wait_share_step_pct=rank['wait_share_step_pct'])
        if cv.exists():r['coverage_label']=json.loads(cv.read_text())['coverage_label']
        payload.append(clean(r))
prefill=[]
if (D/'prefill.csv').exists():
    for r in csv.DictReader((D/'prefill.csv').open()):
        for key in ('ep','c','ttft_mean_s','ttft_p90_s','req_s_gpu'):
            r[key]=float(r[key])
        prefill.append(r)
before_after=[]
for z in csv.DictReader((D/'crossing_changes.csv').open()):
    before_after.append({k:(float(v) if v and k in ('ep','k','before_out_tok_s_gpu','after_out_tok_s_gpu','before_c_fast','before_c_slow','after_c_fast','after_c_slow') else v) for k,v in z.items()})
lib=(S/'chart.umd.js').read_text().split('//# sourceMappingURL=')[0]
assert hashlib.sha256((S/'chart.umd.js').read_bytes()).hexdigest()=='e4cf4d144b222634f2e64ff707cd57b953f8de4b65b231cd5ac6bde114648e4d'
html=(D/'chart.template.html').read_text().replace('/* LIB */',lib).replace('/* DATA */',json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)).replace('/* CROSS */',json.dumps(before_after,ensure_ascii=False,separators=(',',':'),allow_nan=False)).replace('/* PREFILL */',json.dumps(prefill,ensure_ascii=False,separators=(',',':'),allow_nan=False))
(D/'charts.html').write_text(html.replace('</html>','<!--'+(S/'Chart.js-LICENSE.md').read_text()+'-->\n</html>'))
