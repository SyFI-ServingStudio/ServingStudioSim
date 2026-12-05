"""Resolve every fixed-budget crossing and sample the neighborhood of its throughput plateau."""
import argparse
from wave import D,make,rolling
from budget_metrics import observations
from budget_sweep import caps
from summarize import select
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('layouts');parser.add_argument('--cap',nargs='*',type=int)
    parser.add_argument('--greedy',action='store_true');args=parser.parse_args()
    for step in range(3):
        todo=[]
        for layout in args.layouts.split(','):
            for cap in caps(layout):
                if args.cap and cap not in args.cap:continue
                variant=('greedy_' if args.greedy else 'fixed_')+str(cap)
                for trace in ('agentx','v31'):
                    root=D/'runs_verified'/variant
                    runs=[ok.parent for ok in root.glob(f'{trace}_{layout}_c*/success')]
                    if len(runs)<2:continue
                    rows=sorted(observations(runs),key=lambda r:r['c'])
                    rows=[r for r in rows if r['n']]
                    if not rows:continue
                    points=select(rows);loads=set()
                    if not any(lbl=='TTFT 1 s' for lbl,*_ in points):
                        if rows[0]['ttft_mean_s']>1:loads.update([1,max(2,rows[0]['c']//2)])
                        elif rows[-1]['ttft_mean_s']<1:loads.add(rows[-1]['c']*2)
                    for label,a,b,w in points:
                        lo,hi=a['c'],b['c']
                        if label=='TTFT 1 s':
                            if hi-lo>1 and (hi-lo)/max(lo,1)>.025 and min(abs(a['ttft_mean_s']-1),abs(b['ttft_mean_s']-1))>.004:
                                loads.update(((lo+hi)//2,max(lo+1,min(hi-1,round(lo+(hi-lo)*w)))))
                        elif step==0:
                            loads.update(round(lo*k) for k in (.9,1.1))
                            if lo>=rows[-1]['c']:loads.add(round(lo*1.4))
                    existing={r['c'] for r in rows}
                    src=D.parent/'step0'/('agentx_long.csv' if trace=='agentx' else 'v31.csv')
                    for c in {max(1,min(v,6288 if trace=='agentx' else 8723)) for v in loads}-existing:
                        todo.append(make(trace,layout,c,variant,src,10800000))
        if not todo:break
        rolling(todo)
if __name__=='__main__':main()
