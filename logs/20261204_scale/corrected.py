"""Run measured-imbalance curves. Use full, same-load crossings before filling the rest of the grid."""
import sys
from prepare import D,TPL,make,BASE
from runpool import rolling
def generate(full=False):
    tasks=[]
    for tr in ('agentx','v31'):
        for ep in (16,32,64):
            for l in TPL:
                for k in (8,0):
                    if full:cs=sorted(set(BASE+[ep*n for n in [4,6,8,12,16,24,32,48,64]]))
                    elif k==8:
                        ns=[4,8,12,16,24,32] if l!='tp8' else [1,2,4,8,12,16]
                        cs=[n*ep for n in ns]
                    else:cs=[1,ep//2,ep*2,ep*8]
                    for c in cs:tasks.append(make(tr,l,ep,k,c,'corrected'))
    return tasks
if __name__=='__main__':
    if '--complement' in sys.argv:
        anchors={r for r,p in generate(False)}
        rolling([q for q in generate(True) if q[0] not in anchors])
    else:
        rolling(generate('--full' in sys.argv))
