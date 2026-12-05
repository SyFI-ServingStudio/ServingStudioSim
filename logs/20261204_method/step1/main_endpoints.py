"""Add low-load endpoints after a calibration shift and resolve the first upward crossing."""
from wave import D,make,rolling
from refine_crossing import measured
def main():
    layouts=['owner_g8','owner_g4','tp8','dp8','cp1','cp2','cp4','cp8','pp8']
    for iteration in range(3):
        q=[]
        for l in layouts:
            for t in ['agentx','v31']:
                rr=sorted((int(f.parent.name.rsplit('_c',1)[1]),measured(f.parent)) for f in (D/'runs_verified/production').glob(f'{t}_{l}_c*/success'))
                if not rr:continue
                cs=set()
                if rr[0][1]>1.0:cs.update([1,8,16,32,48,64,max(1,rr[0][0]//2)])
                p=next(((a,b) for a,b in zip(rr,rr[1:]) if a[1]<=1<=b[1]),None)
                if p:
                    (lo,a),(hi,b)=p
                    if hi-lo>1 and min(abs(a-1),abs(b-1))>.002:
                        cs.update(((lo+hi)//2,min(hi-1,max(lo+1,round(lo+(hi-lo)*(1-a)/(b-a))))))
                for c in cs-{n for n,_ in rr}:
                    q.append(make(t,l,c,'production',D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv'),10800000))
        if not q:return
        rolling(q)
if __name__=='__main__':main()
