"""Select the first rising mean-TTFT crossing and preserve both bracketing measurements."""
import csv
from collections import defaultdict
from prepare import D
from summarize import write
def crossings():
    curves=defaultdict(list)
    for r in csv.DictReader((D/'prefill.csv').open()):
        for k,v in list(r.items()):
            if k not in ('trace','layout','status','raw_family'):r[k]=float(v)
        curves[r['trace'],r['layout'],int(r['ep'])].append(r)
    out=[]
    for (tr,layout,ep),rows in sorted(curves.items()):
        rows.sort(key=lambda r:r['c'])
        pair=next(((a,b) for a,b in zip(rows,rows[1:]) if a['ttft_mean_s']<=1<=b['ttft_mean_s']),None)
        z=dict(trace=tr,layout=layout,ep=ep,status='ESTIMATED',bracket=bool(pair))
        ok=[r for r in rows if r['ttft_mean_s']<=1]
        z['reach']='bracket' if pair else ('all_below' if len(ok)==len(rows) else 'no_rising_bracket' if ok else 'all_above')
        if ok:
            v=max(ok,key=lambda p:p['req_s_gpu'])
            z.update(best_le1_c=int(v['c']),best_le1_req_s_gpu=v['req_s_gpu'],best_le1_ttft_s=v['ttft_mean_s'],
                     best_le1_hour_drift_pct=100*(v['hour3_req_s_gpu']/v['hour2_req_s_gpu']-1) if v['hour2_req_s_gpu'] else None)
        if pair:
            a,b=pair;w=(1-a['ttft_mean_s'])/(b['ttft_mean_s']-a['ttft_mean_s'])
            z.update(c_low=int(a['c']),c_high=int(b['c']),ttft_low_s=a['ttft_mean_s'],ttft_high_s=b['ttft_mean_s'],
                hour_drift_low_pct=100*(a['hour3_req_s_gpu']/a['hour2_req_s_gpu']-1) if a['hour2_req_s_gpu'] else None,
                hour_drift_high_pct=100*(b['hour3_req_s_gpu']/b['hour2_req_s_gpu']-1) if b['hour2_req_s_gpu'] else None,
                req_s_gpu=(1-w)*a['req_s_gpu']+w*b['req_s_gpu'],ttft_p90_s=(1-w)*a['ttft_p90_s']+w*b['ttft_p90_s'])
        out.append(z)
    write('prefill_at1s.csv',out)
    return out
if __name__=='__main__':crossings()
