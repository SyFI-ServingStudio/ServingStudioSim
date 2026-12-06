"""Tile a decode trace: K copies, each shuffled with its own seed, ids renumbered.

usage: python experiments/m4_decode/tile.py <trace>_full_k<k> <K>   -> trace/m4/decode/<name>_x<K>.csv

The ideal device stands for 64 GPUs and drains one copy of AgentX (395,308 requests) in under
an hour at c>=64, so a 3 h run needs several copies. Rows keep their (prefix, output, accept)
values; only the order and ids change. Arrival times are rewritten 0, 1, 2, ... (saturated mode).
"""
import csv, random, sys
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "trace/m4/decode"
name, k = sys.argv[1], int(sys.argv[2])
with (D / f"{name}.csv").open() as f:
    r = csv.reader(f)
    head = next(r)
    rows = list(r)
i_id, i_arr = head.index("id"), head.index("arrival_time")
with (D / f"{name}_x{k}.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(head)
    n = 0
    for copy in range(k):
        order = rows[:]
        random.Random(copy).shuffle(order)
        for row in order:
            row = row[:]
            row[i_id] = str(n)
            row[i_arr] = str(n)
            w.writerow(row)
            n += 1
print(name, k, n)
