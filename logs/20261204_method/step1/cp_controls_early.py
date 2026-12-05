"""Schedule independent tier/SRPT controls without waiting for an unrelated overloaded straggler."""
from budget_metrics import observations
from summarize import select
from wave import D,make,rolling
q=[]
for l in ['cp8','cp4','cp2','cp1']:
    for t in ['agentx','v31']:
        successes=sorted(x.parent for x in (D/'runs_verified/production').glob(f'{t}_{l}_c*/success'))
        for _,a,b,w in select(observations(successes)):
            c=a['c'] if w<.5 else b['c']
            for v in ['fifo','short','fair_long','budget4k','cp_parallel_tiers']+(['noshare'] if t=='agentx' else []):
                src=D/'agentx_no_cross.csv' if v=='noshare' else D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv')
                q.append(make(t,l,c,v,src,10800000))
rolling(q)
