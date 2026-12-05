"""Matched capacity and scheduling with isolated changes to host read bandwidth."""
from wave import D,make,rolling
from reduce import write
from summarize import source_data,run_info
from ledger import tier
import sys
coords=[('agentx','tp8',144),('agentx','tp8',256),('v31','tp8',334),('v31','tp8',640),('agentx','owner_g8',98),('agentx','owner_g8',1024),('v31','owner_g8',544),('v31','owner_g8',4096)]
def main():
    q=[]
    for t,l,c in coords:
        for v in ['dram_half','ssd_half','tier_double']:
            src=D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv')
            q.append(make(t,l,c,v,src,10800000))
    if '--reduce' not in sys.argv:rolling(q)
    source,_=source_data();out=[]
    for t,l,c in coords:
        for v in ['production','dram_half','ssd_half','tier_double']:
            r=D/'runs_verified'/v/f'{t}_{l}_c{c}'
            if not (r/'success').exists():continue
            metrics,_=run_info(r,source);io=tier(r)
            out.append(dict(trace=t,layout=l,c=c,campaign=v,req_s_gpu=metrics['req_s_gpu'],ttft_mean_s=metrics['ttft_mean_s'],
                            ttft_p90_s=metrics['ttft_p90_s'],dram_read_GBps_gpu=io['dram_read_GBps_gpu'],ssd_read_GBps_gpu=io['ssd_read_GBps_gpu']))
    write('host_bandwidth.csv',out)
if __name__=='__main__':main()
