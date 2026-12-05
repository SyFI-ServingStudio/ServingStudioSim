"""Build the full AgentX replay from turn zero with hash-verified causal sharing."""
import csv
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import numpy as np

here = Path(__file__).resolve().parent
workspace = here.parents[3]
sys.path.insert(0, str(workspace / "wt-glm53-xprefix/trace/agentx"))
from agentx_to_sessions import Corpus, Converter

graph_path = workspace / "wt-glm53-pd/trace/pd_cluster_full/agentx_graph_062126_full.json.gz"
full = json.load(gzip.open(graph_path))
src = next(Path("/raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots").glob("*/traces.jsonl"))
corpus = Corpus(full, src)
opts = SimpleNamespace(mode="full", tree_idle_cap_s=float("inf"), global_prefix_tokens=0, cross_stream_breaks=True, cross_stream_prefix=True)
conv = Converter(corpus, opts)
fields = "request_id session_id round_idx arrival_time_ms prefix_len input_len output_len tool_wait_after_ms spawned_by spawn_wait_ms depends_on prefix_from prefix_from_len".split()
with (here/"agentx.csv").open("w") as out:
    wr = csv.writer(out)
    wr.writerow(fields)
    for i in range(4 * len(full["roots"])):
        conv.tree(i, -1, full["roots"][i % len(full["roots"])], None)
        for r in conv.rows:
            wr.writerow([r.rid,r.sid,r.k,0,r.prefix,r.inp,r.out,r.wait,r.spawned_by,'' if r.spawn_wait is None else r.spawn_wait,';'.join(r.depends_on),r.prefix_from,r.prefix_from_len or ''])
        conv.rows.clear()
        conv.meta.clear()
print("roots",len(full["roots"]),"replay",conv.stats,flush=True)
v31 = pd.read_csv(workspace/"wt-m4-workload/trace/m4_workload/v31pd_preserving_m4al45.csv", dtype={"session_id":str}).drop(columns=["accept_rate"])
v31.to_csv(here/"v31.csv",index=False)
stats=[]
for name in ["agentx","v31"]:
    d=pd.read_csv(here/f"{name}.csv",dtype={"session_id":str},keep_default_na=False)
    tree=d.session_id.str.split("_").str[0] if name=="agentx" else d.session_id
    if name=="agentx":
        d=d.loc[tree.astype(int)<len(full["roots"])].copy()
        tree=tree.loc[d.index]
    p=d.prefix_len
    cross=pd.to_numeric(d.prefix_from_len,errors="coerce").fillna(0) if name=="agentx" else p*0
    shared=np.maximum(p,cross)
    items={"input_tok":p+d.input_len,"own_prefix_tok":p,"cached_candidate_tok":shared,"additional_cross_tok":shared-p,"fresh_tok":p+d.input_len-shared,"output_tok":d.output_len,"rounds_per_stream":d.groupby("session_id").size(),"rounds_per_tree":d.groupby(tree).size(),"children_per_tree":d.groupby(tree).session_id.nunique()-1,"tool_wait_ms_including_terminal":d.tool_wait_after_ms,"tool_wait_ms_nonterminal":d.loc[d.round_idx<d.groupby("session_id").round_idx.transform("max"),"tool_wait_after_ms"]}
    if name=="agentx": items["spawn_wait_ms"]=pd.to_numeric(d.spawn_wait_ms,errors="coerce").dropna()
    for key,x in items.items():
        stats.append(dict(trace=name,metric=key,n=len(x),total=x.sum(),mean=x.mean(),p50=x.median(),p90=x.quantile(.9),p99=x.quantile(.99),maximum=x.max()))
    audit=dict(requests=len(d),roots=tree.nunique(),streams=d.session_id.nunique(),cross_rows=int((cross>p).sum()),prompt_gt_256000=int((items["input_tok"]>256000).sum()),prompt_gt_1Mi=int((items["input_tok"]>1048576).sum()))
    (here/f"{name}.json").write_text(json.dumps(audit,indent=2))
pd.DataFrame(stats).to_csv(here/"workload.csv",index=False)
