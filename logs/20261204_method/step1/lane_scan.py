"""Run a newly qualified layout using the same full workload and rolling pool."""
from wave import D,make,rolling
import argparse
def main():
    a=argparse.ArgumentParser();a.add_argument('layouts');a.add_argument('--tiers',action='store_true');args=a.parse_args()
    q=[]
    for l in args.layouts.split(','):
        for t,loads in [('agentx',[4,32,64,96,128,160,192,224,256,320,384,512,768,1024,1536]),('v31',[16,128,256,384,512,640,768,896,1152,1536,2048,3072,4096])]:
            src=D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv')
            if args.tiers:
                for c in ([128,320,768] if t=='agentx' else [640,1536,3072]):q.append(make(t,l,c,'cp_parallel_tiers',src,10800000))
            else:
                for c in loads:q.append(make(t,l,c,'production',src,10800000))
    rolling(q)
if __name__=='__main__':main()
