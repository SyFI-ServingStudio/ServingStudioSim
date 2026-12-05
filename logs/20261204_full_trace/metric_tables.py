"""Generate report tables from verified full-window metrics."""
import csv
from pathlib import Path

base=Path(__file__).parent
rows=list(csv.DictReader((base/"metrics.csv").open()))
layouts=["tp8","dp8","owner_g8","owner_g4"]
names=dict(zip(layouts,["TP8","DP8","DPA-TPW g8","DPA-TPW g4"]))
assert len(rows)==42
def display(r,k,d=1,mul=1.):
    return f"{float(r[k])*mul:.{d}f}"

def tables(mode):
    lines=[]
    for trace,label in [("agentx","AgentX"),("v31","TraceLab v3.1")]:
        sub=sorted([r for r in rows if r["trace"]==trace and r["kv_mode"]==mode],key=lambda r:(int(r["concurrency"]),layouts.index(r["layout"])))
        lines.extend([f"### {label}", "", "| 并发 | 布局 | 输出 tok/s/GPU | TTFT p50 / p90（s） | TPOT p50 / p90（ms） | 前缀命中 % | KV 占用 % |", "|---:|---|---:|---:|---:|---:|---:|"])
        for r in sub:
            row=[r["concurrency"],names[r["layout"]],display(r,"output_tps"),
                 " / ".join(display(r,k,3,.001) for k in ("ttft_p50_ms","ttft_p90_ms")),
                 " / ".join(display(r,k,2) for k in ("tpot_p50_ms","tpot_p90_ms")),
                 display(r,"hit_pct",2),display(r,"kv_pct")]
            lines.append("| "+" | ".join(row)+" |")
        lines.extend(["","| 并发 | 布局 | 平均迭代 ms | MoE % | Attention % | Indexer % | 通信 % | 其他 % |",
                      "|---:|---|---:|---:|---:|---:|---:|---:|"])
        for r in sub:
            row=[r["concurrency"],names[r["layout"]],display(r,"mean_iter_ms",2),
                 *(display(r,k+"_pct") for k in ("MoE","attention","indexer","comm","other"))]
            lines.append("| "+" | ".join(row)+" |")
        lines.append("")
    return "\n".join(lines)
for mode in ["base","1000GB"]:
    (base/(mode+"-tables.md")).write_text(tables(mode))
