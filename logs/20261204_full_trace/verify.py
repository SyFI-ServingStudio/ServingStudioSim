"""Validate source snapshots, hardware and workload settings, raw roots, and report coverage."""
import csv
import json
import sqlite3
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

study = Path(__file__).parent
rows = list(csv.DictReader((study/"metrics.csv").open()))
assert len(rows)==42
seen=set()
initial="2b90b07e"
kind="sparse_shared_kv_mqa_attention"
db=Path(f"profiling/profile_db/{kind}.db")
final=(study/"final-commit.txt").read_text().strip()
changed = subprocess.check_output(["git","diff","--name-only",initial,final,"--","profiling/profile_db"],text=True).splitlines()
assert changed==[str(db)], changed
sim_changes = subprocess.check_output(["git","diff","--name-only",initial,final,"--","simulator","analyzer","launcher"],text=True).splitlines()
assert not sim_changes,sim_changes
with tempfile.NamedTemporaryFile() as f:
    f.write(subprocess.check_output(["git","show",f"{initial}:{db}"])); f.flush()
    c=sqlite3.connect(f"file:{db}?mode=ro",uri=True)
    c.execute("attach database ? as old",(f.name,))
    # Ignore SQLite surrogate IDs and DB header counters. Check every measured field.
    cols = ",".join(x[1] for x in c.execute(f"pragma table_info({kind})") if x[1] not in ("id","created_at"))
    diff=f"select {cols} from main.{kind} except select {cols} from old.{kind}"
    rev=f"select {cols} from old.{kind} except select {cols} from main.{kind}"
    for sql in (diff,rev):
        changes=c.execute(f"select gpu_name,backend,num_q_heads,count(*) from ({sql}) group by 1,2,3").fetchall()
        assert changes==[("NVIDIA B200","gluon_paged_tcgen05",16,1503)], changes
for r in rows:
    name=r["layout"]+"_"+r["kv_mode"]+"_c"+r["concurrency"]
    run=study/"runs"/r["trace"]/name
    cap=int(r["concurrency"])
    loc=r["layout"]
    key = r["trace"],loc,r["kv_mode"],cap
    assert key not in seen
    seen.add(key)
    assert (run/".complete").exists()
    cfg=yaml.safe_load((run/"raw/run_config.yaml").read_text())
    w=cfg["workload"]
    g,=cfg["pools"]["main"]["groups"]
    assert g["gpu"]=="NVIDIA B200" and g["replicas"]==1 and cfg["deployment"]=="unified"
    assert g["arch"]["moe_path"]=="mega_moe" and g["arch"]["routing"]=="uniform"
    assert g["worker"]["attn_gpu_memory_gb"]==(1000 if r["kv_mode"]=="1000GB" else {"tp8":44,"dp8":9,"owner_g8":44,"owner_g4":39}[loc])
    assert w["duration_ms"]==10800000 and w["max_concurrency"]==cap
    if r["trace"]=="agentx":
        assert set(w["input_file_tags"])=={"dependency","speculative"}
        assert (w["tree_idle_cap_s"],w["system_idle_cap_s"])==(300,10)
        assert w["arrival_mode"]=="saturated" and Path(w["trace_files"][0]).name=="agentx_uncapped_m4al45.csv"
    else:
        assert w["arrival_mode"]=="trace_timed" and w["request_rate"]==2.0
        assert Path(w["trace_files"][0]).name=="v31pd_preserving_m4al45.csv"
    s=json.loads((run/"reports/analyzer_timing.json").read_text())["subjects"]
    assert {x["name"] for x in s if x["status"]=="ok"}=={"slo-general","throughput","kv-occupancy","kernel-time-share"}
    parts=sum(float(r[k+"_pct"]) for k in ["MoE","attention","indexer","comm","other"])
    assert abs(parts-100)<1.e-6 and int(r["iterations"])>0
assert Counter(r["kv_mode"] for r in rows)=={"base":28,"1000GB":14}
expected={(t,l,k,c) for t,loads in [('agentx',[8,16,32,64]),('v31',[10,25,50])] for c in loads
          for l in ['tp8','dp8','owner_g8','owner_g4'] for k in (['base','1000GB'] if l in ['tp8','owner_g8'] else ['base'])}
assert expected==seen
audit={"first_commit":initial,"final_commit":final,"trace_inputs":(study/"trace.sha256").read_text().splitlines(),
       "profile_db_git_tree":subprocess.check_output(["git","rev-parse",f"{final}:profiling/profile_db"],text=True).strip(),
       "changed_timing_rows":changes,"runs":len(rows),"iterations":sum(int(r["iterations"]) for r in rows),
       "max_reconcile_ms":max(float(r["max_reconcile_error_ms"]) for r in rows),
       "max_throughput_counter_discrepancy_pct":max(abs(float(r["counter_tps"])/float(r["output_tps"])-1)*100 for r in rows),
       "subjects_ok":4*len(rows),"v31_dp8_max_admitted_context":{}}
for cap in (10,25,50):
    t=pq.read_table(study/f"runs/v31/dp8_base_c{cap}/raw/request_slo.parquet",columns=["declared_prefix_tokens","fresh_prompt_tokens","target_output_tokens"])
    max_ctx=int(max(sum(t[k].to_numpy() for k in t.column_names)))
    assert max_ctx <= 484800
    audit["v31_dp8_max_admitted_context"][cap]=max_ctx
(study/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print(json.dumps(audit,indent=2))
