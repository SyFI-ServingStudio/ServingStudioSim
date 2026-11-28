# Collect analyzer phase-breakdown payloads (cluster level) into breakdown.json for the artifact.
# Source: logs/20261126_24_phase_breakdown/c<conc>/<dep>/payloads/phase_breakdown.json (window 30-90 min).
import json,glob,os,re
root="logs/20261126_24_phase_breakdown"; out={}
for f in sorted(glob.glob(f"{root}/c*/*/payloads/phase_breakdown.json")):
    conc=int(re.search(r"/c(\d+)/",f).group(1)); dep=f.split("/")[-3]
    c=json.load(open(f))["cluster"]
    rows=[l for l in open(f"{root}/c{conc}/phase_compare.csv") if l.startswith(dep+",cluster,")][0].split(",")
    out.setdefault(str(conc),{})[dep]={"real":c.get("real_gpu_s"),"idle":c["idle_gpu_s"],"out":float(rows[20]),"prefill_tok":float(rows[21]),
      "classes":{k:{"imb":v["imbalance_gpu_s"],"iter_ms":v["mean_iteration_ms"],"groups":{g:x for g,x in v["kernel_groups_gpu_s"].items() if x>0.5}} for k,v in c["classes"].items() if v["busy_gpu_s"]>0}}
json.dump(out,open("artifacts/glm53_deploy_compare/breakdown.json","w"),ensure_ascii=False)
print({k:list(v) for k,v in out.items()})
