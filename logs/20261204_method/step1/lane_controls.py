"""Matched scheduler and tier sensitivity at one-second and high-load measured endpoints."""
import csv,sys
from wave import D,make,rolling
q=[]
layouts=sys.argv[1].split(',')
for op in csv.DictReader((D/'operating_points.csv').open()):
    t,l=op['trace'],op['layout']
    if l not in layouts:continue
    c=int(op['c_lo'] if float(op['weight_hi'])<.5 else op['c_hi'])
    campaigns=['fifo','short','budget4k','fair_long']
    if l.startswith('cp'):campaigns+=['cp_parallel_tiers']
    if t=='agentx':campaigns+=['noshare']
    for v in campaigns:
        src=D/'agentx_no_cross.csv' if v=='noshare' else D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv')
        q.append(make(t,l,c,v,src,10800000))
rolling(q)
