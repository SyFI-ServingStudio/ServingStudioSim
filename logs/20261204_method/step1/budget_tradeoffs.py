"""Attribute the two budgets' observed difference at identical trace concurrency."""
import csv,math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from budget_details import details
from budget_results import physical
from reduce import D,write
def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def main():
    curves=defaultdict(dict)
    for r in read('budget_curves'):
        if r['budget']!='adaptive':curves[r['trace'],r['layout'],int(r['budget'])][int(r['c'])]=r
    points={(r['trace'],r['layout'],r['budget'],r['target']):r for r in read('budget_points')}
    comparisons=[];jobs=set()
    for best in read('budget_best'):
        t,l,goal=best['trace'],best['layout'],best['target'];b=int(best['best_fixed'])
        p=points[t,l,str(b),goal];target_c=int(p['c_hi'] if float(p['weight_hi'])>=.5 else p['c_lo'])
        budgets=sorted(k for nt,nl,k in curves if (t,l)==(nt,nl))
        pos=budgets.index(b)
        for adj in budgets[max(0,pos-1):pos]+budgets[pos+1:pos+2]:
            common=curves[t,l,b].keys() & curves[t,l,adj].keys()
            if not common:continue
            c=min(common,key=lambda v:(abs(math.log((v+.01)/(target_c+.01))),v))
            def path(cap):
                return D/'runs_verified'/(('greedy_' if l=='pp8' else 'fixed_')+str(cap))/f'{t}_{physical(l)}_c{c}'
            a,d=path(b),path(adj);comparisons.append((t,l,goal,b,adj,c,target_c,a,d));jobs.update((a,d))
    jobs=sorted(jobs)
    with ThreadPoolExecutor(5) as pool:samples=dict(zip(jobs,pool.map(details,jobs)))
    rows=[]
    for t,l,goal,b,adj,c,target_c,x,y in comparisons:
        out=dict(trace=t,layout=l,target=goal,best_fixed=b,compared_fixed=adj,common_c=c,best_endpoint_c=target_c)
        for prefix,cap,detail in [('best_',b,samples[x]),('other_',adj,samples[y])]:
            for k in ['req_s_gpu','ttft_mean_s','ttft_p90_s','half_drift_pct']:out[prefix+k]=curves[t,l,cap][c][k]
            for k in ['MoE','GEMM','rank_wait','rank_wait_attention','rank_wait_dense_mlp','rank_wait_other','attention_wait_us_per_layer_step','dense_wait_us_per_layer_step','stage_bubble','idle','collectives','short_queue_p90_ms','short_after_admit_p90_ms','first_stage_iter_p90_ms','total']:
                out[prefix+k]=detail.get(k)
        rows.append(out)
    write('budget_tradeoffs.csv',rows);print(len(rows),'matched-concurrency budget pairs')
if __name__=='__main__':main()
