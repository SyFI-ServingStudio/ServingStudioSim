"""Geometry-based useful work and cold-weight byte floors beside the measured fused time."""
import csv,json
from prepare import D,R
from summarize import write
def make():
    data=json.loads((R/'gpu/spec.json').read_text())
    devices=data if isinstance(data,list) else data['gpus']
    b200=next(g for g in devices if 'NVIDIA B200' in g.get('aliases',[]))
    bw=b200['mem_bandwidth_gbps']*1e9
    curves=list(csv.DictReader((D/'busiest_curves.csv').open()))
    out=[];h=7168;i=5120
    def work(r):
        return 6*h*i*(int(r['busiest_rows'])+int(r['tokens']))
    for r in curves:
        ep,t=int(r['ep']),int(r['tokens'])
        anchor=next(a for a in curves if a['ep']==r['ep'] and a['tokens']=='8192')
        bytes_=3*h*i*(.5*int(r['busiest_active_experts'])+1) # routed MXFP4, shared FP8
        time=float(r['local_ms'])
        out.append(dict(ep=ep,tokens=t,status=r['status'],active_routed=int(r['busiest_active_experts']),
            busiest_rows=int(r['busiest_rows']),weight_payload_MB=bytes_/1e6,
            nominal_B200_TB_s=bw/1e12,ideal_cold_weight_us=bytes_/bw*1e6,
            useful_GFLOP=work(r)/1e9,anchor_effective_PF_s=work(anchor)/float(anchor['local_ms'])/1e12,
            compute_time_at_anchor_rate_us=work(r)/work(anchor)*float(anchor['local_ms'])*1000,
            measured_local_us=time*1000,modeled_us=float(r['modeled_ms'])*1000))
    write('kernel_roofline.csv',out)
if __name__=='__main__':make()
