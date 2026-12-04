# Inject run metrics into index.html between the RESULTS markers.
# Sources (2026-11-28): results_v31_off_v56.jsonl = the v3.1 MegaMoE-off rows exactly as published in v56 (the older
# v31_*.jsonl files are stale: they lack 14 colo_dp1024/2048 rows and later edits); results_agentx_off.jsonl,
# results_agentx_mega.jsonl, results_v31_mega.jsonl from logs/20261128_4_agentx_matrix and logs/20261128_5_mega_matrix.
import json,glob,re,sys
rows=[json.loads(l) for f in sorted(glob.glob("results_*.jsonl")) for l in open(f) if l.strip()]
for r in rows:
    r.pop("run_dir", None)
    if r.get("tot") is None: r["tot"] = r["out_tok"] + r["prefill_tok"]  # v3.1 phase rows lacked tot (broke the heatmap, 2026-11-28)
rows.sort(key=lambda r:(r["opt"],r["trace"],bool(r.get("mega")),r["conc"]))
assert len({(r["opt"],r["trace"],bool(r.get("mega")),r["conc"]) for r in rows})==len(rows), "duplicate rows"
s=open("index.html").read()
body="\n".join("  "+json.dumps(r,ensure_ascii=False)+"," for r in rows)
s=re.sub(r"/\*RESULTS\*/.*?/\*END\*/", lambda m:"/*RESULTS*/[\n"+body+"\n]/*END*/", s, flags=re.S)
open("index.html","w").write(s); print(len(rows),"rows")

bd=json.load(open("breakdown.json"))
s=open("index.html").read()
s=re.sub(r"/\*BREAKDOWN\*/.*?/\*END\*/", lambda m:"/*BREAKDOWN*/"+json.dumps(bd,ensure_ascii=False)+"/*END*/", s, flags=re.S)
open("index.html","w").write(s); print("breakdown injected")
