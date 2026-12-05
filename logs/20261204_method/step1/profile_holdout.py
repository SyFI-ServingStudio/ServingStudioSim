"""Compare estimates frozen before the 16K/32K measurements against the new B200 measurements."""
import csv,json
from ideal_pricing import source_points
from reduce import D,write
def main():
    result=[]
    for table,runtime in [('early_ideal_prices.csv','runtime_pp'),('early_wide_prices.csv','runtime_wide')]:
        for r in csv.DictReader((D/table).open()):
            k=r['kind'];s=json.loads(r['source_spec'])
            if 'per_rank_tokens' in s:continue
            unit=dict(gpu_name='NVIDIA B200',backend=r['backend'])
            axis,rs=source_points(D/runtime/'profiling/profile_db',k,unit,s)
            n=s[axis]
            if n not in rs:continue
            original=float(r['time_ms']);measured=rs[n]['time_ms']
            result.append(dict(family='ideal EP1' if runtime=='runtime_pp' else 'wide deployment',kind=k,rows=n,
                previous_measured_anchor=r['measured_anchor'],previous_estimate_ms=original,measured_ms=measured,
                estimate_minus_measured_pct=100*(original/measured-1),update='B200 native row',rule=r['rule']))
    write('profile_holdout.csv',result)
if __name__=='__main__':main()
