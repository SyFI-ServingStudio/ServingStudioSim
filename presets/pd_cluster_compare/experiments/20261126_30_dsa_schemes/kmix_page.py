# kernel_mix_<grid>.json -> page series: one series per leaf kernel (base name; same-name leaves in different blocks
# summed), only kernels whose largest wall share anywhere is < SMALL s per 1M tokens merged into "其他小 kernel".
# Injects into /*KMIX*/.../*END*/ of the artifact. Run from wt-pd-cluster: python3 .../kmix_page.py fine
import json, re, sys
D = "logs/20261126_30_dsa_schemes"; G = sys.argv[1] if len(sys.argv) > 1 else "fine"; SMALL = 0.1
R = json.load(open(f"{D}/kernel_mix_{G}.json"))
base = lambda k: k if "估计" in k else k.split(" (")[0]
peak, catof = {}, {}
for r in R:
    for v in r["schemes"].values():
        for k, x in v["wall"].items():
            b = base(k); acc = sum(y["s"] for kk, y in v["wall"].items() if base(kk) == b)
            peak[b] = max(peak.get(b, 0), acc); catof[b] = x["cat"] or ("通信" if b.startswith("attn_all_reduce") else "其他")
name = lambda b: b if peak[b] >= SMALL else "其他小 kernel"
order = sorted({name(b) for b in peak}, key=lambda n: -max(peak[b] for b in peak if name(b) == n))
cats = {n: catof[n] if n in catof and peak[n] >= SMALL else "其他小 kernel" for n in order}
runs = []
for r in R:
    o = {"run": r["run"].split("/")[1], "tok": round(r["prefill_tokens"] / 1e6), "cm": {k: round(v, 3) for k, v in r["chunk_mix"].items() if v > 0.001}, "s": {}}
    for s, v in r["schemes"].items():
        for view in ("wall", "gpu"):
            g = {}
            for k, x in v[view].items(): g[name(base(k))] = g.get(name(base(k)), 0) + x["s"]
            if s == "dp" and view == "gpu": g["其他卡等待"] = v["wait"]
            o["s"].setdefault(s, {})[view] = {k: round(x, 4) for k, x in g.items()}
    runs.append(o)
data = {"kernels": order + ["其他卡等待"], "cats": dict(cats, **{"其他卡等待": "等待"}), "runs": runs}
page = "artifacts/glm53_deploy_compare/index.html"
h = open(page).read()
h = re.sub(r"/\*KMIX\*/.*?/\*END\*/", lambda _: "/*KMIX*/" + json.dumps(data, ensure_ascii=False) + "/*END*/", h, count=1, flags=re.S)
open(page, "w").write(h)
print(len(order), "kernels:", order)
