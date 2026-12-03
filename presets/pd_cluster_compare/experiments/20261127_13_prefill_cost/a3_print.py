import json
e=json.load(open('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/a3_eff.json'))
runs=['PD','c1024_mbt1024','c1024_mbt2048','c1024_mbt8192']
keys=sorted(set(e['PD'])|set(e['c1024_mbt1024']), key=lambda k:-(e['c1024_mbt1024'].get(k,[0])[0]+e['PD'].get(k,[0])[0]*0.03))
print(f"{'kernel':48s} "+" ".join(f"{r[:13]:>22s}" for r in runs)+"   (TFLOP/s | GB/s)")
for k in keys[:45]:
    s=f"{k:48s} "
    for r in runs:
        t,f,b=e[r].get(k,[0,0,0])
        s+=f"{(f/t/1e9 if t else 0):10.0f} {(b/t/1e6 if t else 0):10.0f} |" if t else f"{'-':>22s}|"
    print(s)
