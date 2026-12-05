"""Coverage, window counters, budget/supply, and same-load counterfactuals."""
import csv,json
from pathlib import Path
from prepare import D
from summarize import write
versions={}
for family in ['corrected','corrected_repair1','corrected_repair2','corrected_repair3']:
    for p in sorted((D/family).glob('*/*/metrics.json')):
        versions[p.parent.parent.name,p.parent.name]=p
rows=[json.loads(p.read_text()) for p in versions.values()]
expected=len(list((D/'presets_corrected').glob('*/*.yaml')))
fit=[r for r in rows if r['draft_fits'] and r['supply_ok']]
delta=[abs(r['exact_window_output_tokens']-r['counter_output_tokens'])/max(1,r['exact_window_output_tokens']) for r in rows]
audit=dict(expected=expected,reduced=len(rows),admissible=len(fit),unreduced=sorted(p.stem for p in (D/'presets_corrected').glob('*/*.yaml') if (p.parent.name,p.stem) not in versions),
           supply_failures=sum(not r['supply_ok'] for r in rows),draft_failures=sum(not r['draft_fits'] for r in rows),
           samples=sum(r['decode_step_samples'] for r in rows),extrapolated_samples=sum(r['samples_extrapolated'] for r in rows),
           uncovered_samples=sum(r['samples_uncovered'] for r in rows),max_cost_sum_error_ms=max((r['max_cost_tree_error_ms'] for r in rows),default=0),
           max_output_counter_relative_discrepancy=max(delta,default=0),dram_ssd_reads=sum(r['dram_read_bytes']+r['ssd_read_bytes'] for r in rows))
(D/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
cfs=[]
for p in sorted((D/'fixed_ep8').glob('*/*/metrics.json')):
    q=versions.get((p.parent.parent.name,p.parent.name))
    if not q:continue
    obs=json.loads(q.read_text());cf=json.loads(p.read_text())
    assert cf['supply_ok'] and cf['draft_fits']
    keys=('avg_batch','avg_moe_ms','avg_step_ms','user_tok_s','out_tok_s_gpu')
    z={k:obs[k] for k in ('trace','layout','ep','k','concurrency','status')}
    z.update({'scaled_'+k:obs[k] for k in keys})
    z.update({'held_ep8_'+k:cf[k] for k in keys})
    cfs.append(z)
write('counterfactual.csv',cfs)
