"""Build the offline Chart.js dashboard from the published chart tables."""
import csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(path):
    def number(x):
        if x=='':return None
        try:return float(x)
        except ValueError:return x
    return [{k:number(v) for k,v in r.items()} for r in csv.DictReader(path.open())]
data={k:rows(D/(v+'.csv')) for k,v in dict(curve='curves',point='operating_points',detail='decomposition_and_tiers',tail='tail',cache='cache_controls',sched='scheduling',alt='alternative_curves').items()}
data['budgetCurve']=[{k:r.get(k) for k in ('trace','layout','budget','unit','c','req_s_gpu','ttft_mean_s','ttft_p90_s','physical_total_tok_s_gpu','half_drift_pct','oldest_unfinished_s','capacity_busy_pct')} for r in rows(D/'budget_curves.csv')] if (D/'budget_curves.csv').exists() else []
data['ideal']=rows(D/'ideal_comparison.csv') if (D/'ideal_comparison.csv').exists() else []
data['fixed']=rows(D/'budget_points.csv') if (D/'budget_points.csv').exists() else []
from collections import defaultdict
shapes=defaultdict(lambda:defaultdict(float))
for f in sorted(D.glob('kernel_shapes*.csv')):
    for r in rows(f):
        k=(r['layout'],int(r['prefix']),int(r['chunk']),int(r['requests']),r['group']); d=shapes[k]
        d['ms']+=r['critical_ms'];d['floor']+=r['reference_floor_ms'] or 0
data['shape']=[dict(zip(['layout','prefix','chunk','n','group'],k),**v) for k,v in shapes.items()]
html=(D/'templates/dashboard.html').read_text().replace('/*CHARTJS*/',(D/'templates/chart.umd.js').read_text()).replace('/*DATA*/',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
(D/'charts.html').write_text(html)
