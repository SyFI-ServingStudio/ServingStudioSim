"""Three-column TTFT table: ad-hoc (old study) / db5 / db7 at the same headline coordinates.

usage: python merge_headline.py <headline_ttft_db5.csv> <headline_ttft_db7.csv> <out.csv>
Both inputs are tools/m4-pricing/headline.py outputs; their old_* columns are the ad-hoc runs,
new_* the rerun on that DB. Prints a per-lane summary (median over coordinates of each
percentile, and the median db/ad-hoc ratio) after writing the merged rows.
"""
import csv, statistics, sys

a = {(r["lane"], r["coordinate"]): r for r in csv.DictReader(open(sys.argv[1]))}
b = {(r["lane"], r["coordinate"]): r for r in csv.DictReader(open(sys.argv[2]))}
Q = ("p50", "p90", "p99")
out = []
for key in list(a) + [k for k in b if k not in a]:
    ra, rb = a.get(key, {}), b.get(key, {})
    rec = dict(lane=key[0], coordinate=key[1])
    rec["adhoc_n"] = ra.get("old_n") or rb.get("old_n", "")
    for q in Q:
        rec[f"adhoc_{q}"] = ra.get(f"old_ttft_{q}_ms") or rb.get(f"old_ttft_{q}_ms", "")
    rec["db5_n"] = ra.get("new_n", "")
    for q in Q:
        rec[f"db5_{q}"] = ra.get(f"new_ttft_{q}_ms", "")
    rec["db7_n"] = rb.get("new_n", "")
    for q in Q:
        rec[f"db7_{q}"] = rb.get(f"new_ttft_{q}_ms", "")
    out.append(rec)
with open(sys.argv[3], "w") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
    w.writeheader(); w.writerows(out)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


print("lane | n | ad-hoc p50/p90/p99 | db5 p50/p90/p99 | db7 p50/p90/p99 | db5/ad-hoc | db7/ad-hoc | db7/db5   (medians over coordinates, ms)")
for lane in dict.fromkeys(r["lane"] for r in out):
    rows = [r for r in out if r["lane"] == lane and all(num(r[f"{s}_{q}"]) for s in ("adhoc", "db5", "db7") for q in Q)]
    if not rows:
        print(lane, "| no complete rows"); continue
    med = {s: [statistics.median(num(r[f"{s}_{q}"]) for r in rows) for q in Q] for s in ("adhoc", "db5", "db7")}
    rat = lambda x, y: [statistics.median(num(r[f"{x}_{q}"]) / num(r[f"{y}_{q}"]) for r in rows) for q in Q]
    fmt = lambda v: "/".join(f"{x:.0f}" for x in v)
    fr = lambda v: "/".join(f"{x:.2f}" for x in v)
    print(f"{lane} | {len(rows)} | {fmt(med['adhoc'])} | {fmt(med['db5'])} | {fmt(med["db7"])} | {fr(rat('db5','adhoc'))} | {fr(rat("db7","adhoc"))} | {fr(rat("db7","db5"))}")
