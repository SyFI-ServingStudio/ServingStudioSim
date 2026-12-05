"""Match the two expert histogram assumptions at the corrected SLO brackets."""
import csv,json,sys,time
from concurrent.futures import ThreadPoolExecutor
from prepare import D,make
from runpool import run_one
from summarize import summarize,write

def rows():
    old,oc,_=summarize('runs',False)
    new,nc,_=summarize('corrected',False)
    def key(x):return x['trace'],x['layout'],x['ep'],x['k']
    before={key(x):x for x in oc}
    comp=[];demands=set()
    for z in nc:
        keyz=key(z);tr,l,ep,k=keyz
        a=before.get(keyz,{})
        out=dict(trace=tr,layout=l,ep=ep,k=k,status=z['status'])
        for tag,rec in [('before',a),('after',z)]:
            for col in ('reach','c_fast','c_slow','speed_fast','speed_slow','out_tok_s_gpu','logical_tok_s_gpu','usd_1k_req','best_ge100_output','best_ge100_user'):
                out[tag+'_'+col]=rec.get(col)
        va,vb=a.get('out_tok_s_gpu'),z.get('out_tok_s_gpu')
        out['change_output_pct']=100*(vb/va-1) if va and vb else None
        comp.append(out)
        if ep==8:continue
        if z['reach']=='bracket':
            for c in (z['c_fast'],z['c_slow']):demands.add((*keyz,c))
        else:
            valid=[r for r in new if key(r)==keyz and r['supply_ok'] and r['draft_fits'] and r['user_tok_s']]
            if valid:
                rs=[max(valid,key=lambda r:r['user_tok_s']),max(valid,key=lambda r:r['out_tok_s_gpu'])]
                for r in rs:demands.add((*keyz,r['concurrency']))
    return comp,demands

if __name__=='__main__':
    if '--export' in sys.argv:
        comp,_=rows()
        old,_,_=summarize('runs');new,_,_=summarize('corrected',False)
        def ids(rs):
            return {(r['trace'],r['layout'],r['ep'],r['k'],r['concurrency']) for r in rs if r['supply_ok'] and r['draft_fits']}
        common=ids(old)&ids(new)
        by={}
        for family,tag in [('runs','before'),('corrected','after')]:
            for r in summarize(family,False,common)[1]:
                key=r['trace'],r['layout'],r['ep'],r['k']
                v=by.setdefault(key,dict(trace=key[0],layout=key[1],ep=key[2],k=key[3],status=r['status']))
                for col in ('reach','out_tok_s_gpu','logical_tok_s_gpu','c_fast','c_slow','speed_fast','speed_slow'):
                    v[tag+'_'+col]=r.get(col)
        for r in comp:
            key=r['trace'],r['layout'],r['ep'],r['k'];pair=by.get(key,{})
            v,w=pair.get('before_out_tok_s_gpu'),pair.get('after_out_tok_s_gpu')
            r['matched_loads_before_output']=v;r['matched_loads_after_output']=w
            r['matched_change_pct']=100*(w/v-1) if v and w else None
        write('crossing_changes.csv',comp);write('crossing_common_loads.csv',list(by.values()));sys.exit()
    with ThreadPoolExecutor(4) as ex:
        seen=set()
        while True:
            comp,need=rows()
            for tr,l,ep,k,c in sorted(need-seen,key=lambda q:(q[3]!=8,q[0]!='agentx',q[1]!='owner_g8',q[-1])):
                run=D/'runs'/tr/f'{l}_ep{ep}_full_k{k}_c{c}'
                if not (run/'summary.json').exists():
                    ex.submit(run_one,make(tr,l,ep,k,c,'runs'))
            seen.update(need)
            if (D/'compare.stop').exists():break
            time.sleep(30)
