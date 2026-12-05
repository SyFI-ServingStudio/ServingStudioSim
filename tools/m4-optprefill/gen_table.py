"""Render TABLE.md sections from rungs.csv / kinds.csv / locations.csv (numbers only; prose is in TABLE.md head)."""
import csv
from collections import defaultdict

R = list(csv.DictReader(open("rungs.csv")))
K = list(csv.DictReader(open("kinds.csv")))
L = list(csv.DictReader(open("locations.csv")))
ORDER = ["cp1", "cp2", "cp4", "cp8", "pp8", "tp8", "dp8", "owner_g4", "owner_g8"]
NAME = {"cp1": "CP-TP g1", "cp2": "CP-TP g2", "cp4": "CP-TP g4", "cp8": "CP-TP g8", "pp8": "PP8", "tp8": "TP8",
        "dp8": "DP8", "owner_g4": "owner g4", "owner_g8": "owner g8"}
f = lambda x, n=2: f"{float(x):.{n}f}" if x not in ("", "nan") and float(x) == float(x) else "n/a"


def points(trace):
    pts = defaultdict(list)
    for r in R:
        if r["stage"] == "production" and r["trace"] == trace and r["policy"] == "unlocked":
            pts[r["layout"]].append(int(r["concurrency"]))
    return {k: sorted(v) for k, v in pts.items()}


def get(rows, **kw):
    return [r for r in rows if all(r[k] == str(v) for k, v in kw.items())]


def ladder(trace):
    out = ["| 部署 | c | 点 | R0 | R1 | R2 | R3 | R4a | R4b | R5 | R6 | R7 | idle | imbalance (其中 routing) | config | kernel | power | hardware | redundant | fusion | R4a/R0 | 锁定 R4a | 锁定 R5 | 锁定 R6 | 锁定 R7 | 锁定 R4a/R0 |",
           "|---|---:|---|" + "---:|" * 23]
    pts = points(trace)
    for lay in ORDER:
        for i, c in enumerate(pts.get(lay, [])):
            u = get(R, run=f"production_{trace}_{lay}_c{c}", policy="unlocked")[0]
            l = get(R, run=f"production_{trace}_{lay}_c{c}", policy="locked")[0]
            tag = "TTFT 1 s" if i == 0 else ("饱和" if trace == "agentx" else "饱和/峰值")
            pp = "†" if int(u["per_location_unavailable"]) else ""
            out.append("| " + " | ".join([NAME[lay] + pp, str(c), tag] + [f(u[k]) for k in ("R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "R6", "R7", "idle")]
                       + [f"{f(u['imbalance'])} ({f(u['imbalance_routing'])})"] + [f(u[k]) for k in ("config_gap", "kernel_gap", "power_gap", "hardware_gap", "redundant", "fusion")]
                       + [f(u["R4a_over_R0"], 3), f(l["R4a"]), f(l["R5"]), f(l["R6"]), f(l["R7"]), f(l["R4a_over_R0"], 3)]) + " |")
    return "\n".join(out)


CATS = ["attention MSA2", "indexer", "MegaMoE (+gate)", "GEMM", "comm", "other (norm/rope/KV/act/embed)"]


def kinds(trace, which):
    pts = points(trace)
    head = "| 类别 | " + " | ".join(NAME[l] for l in ORDER if l in pts) + " |"
    out = [f"每格：占 kernel 时间份额 · R4a/实际 · 瓶颈（kernel-limits 抽样）", "", head, "|---|" + "---|" * len([l for l in ORDER if l in pts])]
    for cat in CATS:
        cells = []
        for lay in ORDER:
            if lay not in pts:
                continue
            c = pts[lay][which]
            rr = get(K, run=f"production_{trace}_{lay}_c{c}", policy="unlocked", category=cat)
            if not rr:
                cells.append("—"); continue
            r = rr[0]
            b = {"compute": "算力", "memory": "访存", "network": "网络", "compute/memory": "算力/访存"}.get(r["bound_sampled"], r["bound_sampled"])
            cells.append(f"{float(r['share_of_busy_kernel_time'])*100:.1f}% · {f(r['R4a_over_observed'])} · {b}")
        out.append(f"| {cat} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("同一点按类别的 GPU·s/1M prefill token（实际=R2+routing 不均衡；R3 / R4a / R5 / R6）：")
    out.append("")
    out.append("| 部署 | c | " + " | ".join(CATS) + " |")
    out.append("|---|---:|" + "---|" * len(CATS))
    for lay in ORDER:
        if lay not in pts:
            continue
        c = pts[lay][which]
        cells = []
        for cat in CATS:
            rr = get(K, run=f"production_{trace}_{lay}_c{c}", policy="unlocked", category=cat)
            cells.append("—" if not rr else f"{f(rr[0]['observed'])} / {f(rr[0]['R3'])} / {f(rr[0]['R4a'])} / {f(rr[0]['R5'])} / {f(rr[0]['R6'])}")
        out.append(f"| {NAME[lay]} | {c} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def gaps(trace, which, n=5):
    pts = points(trace)
    out = ["| 部署 | c | 最大的 kernel 级差距（位置 · 类型 · 大小，GPU·s/1M token） |", "|---|---:|---|"]
    for lay in ORDER:
        if lay not in pts:
            continue
        c = pts[lay][which]
        items = []
        for r in get(L, run=f"production_{trace}_{lay}_c{c}", policy="unlocked"):
            loc = r["location"].split(".", 1)[1]
            for g, zh in (("config_gap", "config"), ("kernel_gap", "kernel"), ("power_gap", "power"), ("hardware_gap", "hw"), ("redundant", "redundant")):
                v = float(r[g])
                if v == v:
                    items.append((v, f"{loc} · {zh} {v:.2f}"))
        items.sort(reverse=True)
        out.append(f"| {NAME[lay]} | {c} | " + "；".join(t for _, t in items[:n]) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    sec = sys.argv[1]
    print({"ladder_agentx": lambda: ladder("agentx"), "ladder_v31": lambda: ladder("v31"),
           "kinds_ttft": lambda: kinds("agentx", 0), "kinds_sat": lambda: kinds("agentx", 1),
           "gaps_ttft": lambda: gaps("agentx", 0), "gaps_sat": lambda: gaps("agentx", 1)}[sec]())
