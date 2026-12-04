# Per-size single-owner leg times (us): one owner holds C rows x 4096 bf16 (C*8 KiB), group of b B200s.
# MNNVL rows: profile.db (<= 8192) + this job's fill_b{b}.db (16384, 32768). NCCL: this job's rows (b=8 broadcast: 25698-era row).
import json, sqlite3
W = "/raid/kanzhu/ServingStudio/wt-kda-tp-nccl/profiling/profile.db"
CS = [64, 256, 1024, 4096, 8192, 16384, 32768]
out = {}
for b in (2, 4, 8):
    dbs = [sqlite3.connect(W), sqlite3.connect(f"fill_b{b}.db")]
    def mn(kind, be, c):
        key = json.dumps([c] + [0] * (b - 1), separators=(",", ":"))
        for db in dbs:
            r = db.execute(f"select time_ms from {kind} where backend=? and num_gpus=? and hidden_size=4096 and per_rank_tokens=?", (be, b, key)).fetchone()
            if r: return r[0] * 1000
    def nc(kind, c):
        r = dbs[0].execute(f"select time_ms from {kind} where num_gpus=? and message_size_bytes=?", (b, c * 8192)).fetchone()
        return r[0] * 1000 if r else None
    for c in CS:
        row = {"ag_lamport": mn("row_all_gather", "mnnvl_lamport", c), "ag_pull": mn("row_all_gather", "mnnvl_pull", c),
               "bcast": nc("nccl_broadcast", c),
               "rs_lamport": mn("moe_ep_reduce_scatter", "mnnvl_lamport", c), "rs_pull": mn("moe_ep_reduce_scatter", "mnnvl_pull", c),
               "reduce": nc("nccl_reduce", c)}
        out[f"{b}|{c}"] = row
json.dump(out, open("table_sizes.json", "w"), indent=1)
f = lambda v: "—" if v is None else f"{v:.1f}"
print("| b | C rows | MB | AG lamport | AG pull | NCCL bcast | RS lamport | RS pull | NCCL reduce | best in / out |")
print("|---|---|---|---|---|---|---|---|---|---|")
for k, r in out.items():
    b, c = k.split("|")
    bi = min(("mnnvl", min(r["ag_lamport"], r["ag_pull"])), ("nccl", r["bcast"]), key=lambda x: x[1])[0]
    bo = min(("mnnvl", min(r["rs_lamport"], r["rs_pull"])), ("nccl", r["reduce"]), key=lambda x: x[1])[0]
    print(f"| {b} | {c} | {int(c)*8192/2**20:g} | {f(r['ag_lamport'])} | {f(r['ag_pull'])} | {f(r['bcast'])} | {f(r['rs_lamport'])} | {f(r['rs_pull'])} | {f(r['reduce'])} | {bi} / {bo} |")
