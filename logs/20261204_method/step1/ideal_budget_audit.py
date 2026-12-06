"""Compare every achieved fixed-budget reference point with the same trace's full-batch ideal."""
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from reduce import D,write
from ledger import GROUPS
from budget_metrics import cached
from ideal_block_evidence import compute
def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def main():
    ideal={(r['trace'],r['point']=='TTFT 1 s'):r for r in read('ideal_points')}
    kinds=defaultdict(dict)
    for r in read('ideal_kernel_evidence'):
        if r['layout']=='ideal':
            kinds[r['trace'],r['point']=='TTFT 1 s',r['block']][r['kind']]=np.array([float(r[k]) for k in ('gpu_s_1M','gflop_per_token','MB_per_token')])
    out=[];flagged=[];jobs=set()
    for r in read('budget_points'):
        if not r['req_s_gpu'] or r['budget']=='adaptive':continue
        t,l,b,low=r['trace'],r['layout'],r['budget'],r['target']=='TTFT 1 s';w=float(r['weight_hi'])
        base=dict(trace=t,layout=l,budget=b,point=r['status'])
        group='pp8' if l=='pp8_even' else l
        campaign=('greedy_' if l=='pp8' else 'fixed_')+b
        paths=[D/'runs_verified'/campaign/f"{t}_{group}_c{r[x]}" for x in ('c_lo','c_hi')]
        for block in [*GROUPS,'rank_wait','idle','stage_bubble','pipe_transfer_only','total']:
            i=float(ideal[t,low][block]);a=float(r[block]);delta=i-a
            cell=dict(**base,block=block,ideal_gpu_s=i,actual_gpu_s=a,delta=delta,ideal_above=delta>max(.05,.01*a))
            out.append(cell)
            if cell['ideal_above']:
                assert block not in ('rank_wait','idle','pipe_transfer_only','stage_bubble','collectives'),cell
                if block!='total':
                    flagged.append((cell,paths,w,low));jobs.update(paths)
    jobs=sorted(jobs)
    with ThreadPoolExecutor(5) as ex:
        measured=dict(zip(jobs,ex.map(lambda p:cached(p,'sanity-block-v1.json',lambda run:compute(run,False)),jobs)))
    evidence=[]
    for cell,(x,y),w,low in flagged:
        key=cell['block'];ik=kinds[cell['trace'],low,key]
        names={z.split('|',1)[1] for z in measured[x].keys()|measured[y].keys() if z.startswith(key+'|')}
        rk={n:np.array(measured[x].get(key+'|'+n,[0]*3))*(1-w)+np.array(measured[y].get(key+'|'+n,[0]*3))*w for n in names}
        a=sum(ik.values(),np.zeros(3));b=sum(rk.values(),np.zeros(3));assert abs(b[0]-cell['actual_gpu_s'])<max(.05,.001*b[0]),(cell,b)
        top=max(ik.keys()|rk.keys(),key=lambda k:ik.get(k,(0,))[0]-rk.get(k,(0,))[0])
        evidence.append(dict(**cell,top_kind=top,ideal_gflop_per_token=a[1],actual_gflop_per_token=b[1],
                             ideal_MB_per_token=a[2],actual_MB_per_token=b[2],ideal_effective_tflops=a[1]*1000/a[0] if a[0] else float('nan'),actual_effective_tflops=b[1]*1000/b[0] if b[0] else float('nan')))
    write('ideal_budget_sanity.csv',out);write('ideal_budget_exceptions.csv',evidence)
    print(len(out),'fixed-budget block checks;',len(evidence),'kernel-level exceptions quantified')
if __name__=='__main__':main()
