"""Bracket the ideal device's one-second crossing on the same concurrency scale."""
from ideal import D,preset,rolling
from refine_crossing import measured
def main():
    for _ in range(3):
        q=[]
        for t in ('agentx','v31'):
            rows=sorted((int(p.parent.name.rsplit('_c',1)[1]),measured(p.parent)) for p in (D/'runs_verified/ideal').glob(f'{t}_virtual_c*/success'))
            if not rows:continue
            pair=next(((a,b) for a,b in zip(rows,rows[1:]) if a[1]<=1<=b[1]),None)
            if pair:
                (lo,x),(hi,y)=pair
                if hi-lo>1 and min(abs(x-1),abs(y-1))>.002:
                    q.extend(preset(t,c) for c in {min(hi-1,max(lo+1,round(lo+(hi-lo)*(1-x)/(y-x)))),(lo+hi)//2})
            elif rows[0][1]>1 and rows[0][0]>1:q.append(preset(t,1))
        if not q:break
        rolling(q)
if __name__=='__main__':main()
