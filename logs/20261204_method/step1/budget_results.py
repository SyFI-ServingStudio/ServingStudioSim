"""Publish actual concurrency curves and both operating points for every requested token budget."""
import csv,json,sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from budget_details import details
from budget_metrics import observations
from budget_sweep import caps
from reduce import D,write
from summarize import select
from wave import runtime_for
LAYOUTS=['tp8','cp8','cp4','cp2','cp1','pp8','owner_g8','owner_g4','dp8']
SERIES=[*LAYOUTS,'pp8_even']
def physical(l):return 'pp8' if l=='pp8_even' else l
def budgets(l):return [*caps(physical(l))]+([] if l=='pp8_even' else ['adaptive'])
def units(l):return 'stage microbatch' if physical(l)=='pp8' else 'per rank' if l in ('owner_g8','owner_g4','dp8') else 'per node'
def coverage_rows():
    items=[]
    for l in LAYOUTS:
        for b in caps(l):
            f=D/'budget_preflight'/f'{l}_{b}'/'selected.json'
            d=json.loads(f.read_text()) if f.exists() else {}
            items.append(dict(layout=l,budget=b,unit=units(l),usable=d.get('usable',False),arch_cap=d.get('arch_cap'),
                    full_cap_extrap_pct=d.get('at_cap_extrap_pct'),full_cap_jit_pct=d.get('jit_pct'),full_cap_uncovered_pct=d.get('absent_pct'),
                    attempts=' | '.join(str(a.get('error','')) for a in d.get('attempts',[]))))
    return items
def assemble(quick=False):
    avail=coverage_rows();write('budget_coverage.csv',avail)
    curves=[];points=[];jobs=[];best=[];sources={}
    for l in SERIES:
        for b in budgets(l):
            version='production' if b=='adaptive' else ('greedy_' if l=='pp8' else 'fixed_')+str(b)
            files=sorted(p.parent for p in (D/'runs_verified'/version).glob(f'*_{physical(l)}_c*/success'))
            for r in observations(files):
                t,c=r['trace'],r['c']; sources[t,l,b,c]=D/'runs_verified'/version/f'{t}_{physical(l)}_c{c}'
                curves.append({**r,"layout":l,"budget":b,"unit":units(l)})
    write('budget_curves.csv',curves)
    groups=defaultdict(list)
    for r in curves:groups[r['trace'],r['layout'],r['budget']].append(r)
    for l in SERIES:
        for b in budgets(l):
            for t in ['agentx','v31']:
                rr=groups[t,l,b];sel=select(rr)
                for target in ('TTFT 1 s','saturation'):
                    match=next((s for s in sel if (s[0]=='TTFT 1 s')==(target=='TTFT 1 s')),None)
                    nonempty=[r for r in rr if r['n']]
                    light=min(nonempty,key=lambda r:r['c']) if nonempty else {}
                    base=dict(trace=t,layout=l,budget=b,unit=units(l),target=target,tested_loads=len(rr),per_user_tok_s="",tpot_p90_ms="",
                              min_load=light.get('c'),min_load_mean_s=light.get('ttft_mean_s'),lowest_observed_mean_s=min((r['ttft_mean_s'] for r in nonempty),default=None))
                    if not match:
                        state='no completed loads' if not nonempty else 'above 1 s across tested loads including C1' if light['c']==1 and all(r['ttft_mean_s']>1 for r in nonempty) else 'no upward crossing'
                        points.append(dict(**base,status=state));continue
                    status,a,d,w=match;lo,hi=a['c'],d['c']
                    fields=['req_s_gpu','ttft_mean_s','ttft_p90_s','physical_total_tok_s_gpu','actual_prefill_tok_s_gpu','original_io_equivalent_tok_s_gpu','half_drift_pct','oldest_unfinished_s','capacity_busy_pct']
                    row=dict(**base,status=status,c_lo=lo,c_hi=hi,weight_hi=float(w),**{k:float(a[k])*(1-w)+float(d[k])*w for k in fields})
                    before=[r for r in nonempty if r['c']<lo]
                    after=[r for r in nonempty if r['c']>hi]
                    row.update(lo_mean_s=a['ttft_mean_s'],hi_mean_s=d['ttft_mean_s'],
                        lo_req_s_gpu=a['req_s_gpu'],hi_req_s_gpu=d['req_s_gpu'])
                    for label,neighbor in [('previous',max(before,key=lambda r:r['c'],default=None)),('next',min(after,key=lambda r:r['c'],default=None))]:
                        if neighbor:
                            row[label+'_c']=neighbor['c'];row[label+'_req_s_gpu']=neighbor['req_s_gpu']
                    points.append(row);jobs.append((row,sources[t,l,b,lo],sources[t,l,b,hi],w))
    if not quick:
        paths=sorted({p for _,a,d,_ in jobs for p in [a,d]})
        with ThreadPoolExecutor(5) as pool:metric=dict(zip(paths,pool.map(details,paths)))
        for row,a,d,w in jobs:
            for k in sorted(metric[a].keys() & metric[d].keys()):
                if k=='analytic_kinds':
                    row[k]=' '.join(sorted(set((metric[a][k]+' '+metric[d][k]).split())))
                else:row[k]=metric[a][k]*(1-w)+metric[d][k]*w
    write('budget_points.csv',points)
    for l in SERIES:
        for t in ('agentx','v31'):
            for target in ('TTFT 1 s','saturation'):
                eligible=[r for r in points if (r['trace'],r['layout'],r['target'])==(t,l,target) and r['budget']!='adaptive' and 'req_s_gpu' in r]
                qualified=[r for r in eligible if r['status']==target]
                if not eligible:continue
                pick=max(qualified or eligible,key=lambda r:r['req_s_gpu'])
                ctrl=next((r for r in points if (r['trace'],r['layout'],r['target'],r['budget'])==(t,l,target,'adaptive') and 'req_s_gpu' in r),{})
                best.append(dict(trace=t,layout=l,target=target,best_fixed=pick['budget'],req_s_gpu=pick['req_s_gpu'],status=pick['status'],near_best_budgets=' '.join(str(r['budget']) for r in (qualified or eligible) if r['req_s_gpu']>=.98*pick['req_s_gpu']),adaptive_req_s_gpu=ctrl.get('req_s_gpu'),extrapolated_kernel_gpu_pct=pick.get('extrapolated_kernel_gpu_pct')))
    write('budget_best.csv',best)
    print(len(curves),'loads,',len(jobs),'available operating points from',len(avail),'fixed geometry qualifications',flush=True)
if __name__=='__main__':assemble('--quick' in sys.argv)
