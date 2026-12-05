"""Interpolate rank work and the step denominator at the same SLO crossing."""
import csv
from prepare import D
from summarize import write
def main():
    points={(r['trace'],r['layout'],r['ep'],r['k'],r['concurrency']):r for r in csv.DictReader((D/'rank_wait.csv').open())}
    out=[]
    for r in csv.DictReader((D/'at100.csv').open()):
        if r['reach']!='bracket':continue
        common=(r['trace'],r['layout'],r['ep'],r['k'])
        a=points.get((*common,r['c_fast']));b=points.get((*common,r['c_slow']))
        if not (a and b):continue
        w=float(r['weight_slow']);z={k:r[k] for k in ['trace','layout','ep','k','status','c_fast','c_slow','weight_slow']}
        for col in ['slowest_rank_ms','mean_rank_ms','critical_stages_ms','step_ms']:
            z[col]=(1-w)*float(a[col])+w*float(b[col])
        z['slowest_to_mean']=z['slowest_rank_ms']/z['mean_rank_ms']
        z['wait_share_step_pct']=100*(z['critical_stages_ms']-z['mean_rank_ms'])/z['step_ms']
        z['wait_fast_pct']=a['wait_share_step_pct'];z['wait_slow_pct']=b['wait_share_step_pct'];out.append(z)
    write('at100_rank.csv',out)
if __name__=='__main__':main()
