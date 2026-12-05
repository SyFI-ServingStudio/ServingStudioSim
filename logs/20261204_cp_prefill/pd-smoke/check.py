"""Verify routing, ownership, prefix replication and transferred bytes for requests.csv."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def check(raw):
    def rows(file):
        return pq.read_table(raw / file).to_pylist()

    requests = {r["request_id"]: r for r in rows("request_slo.parquet")}
    assert len(requests) == 4 and all(r["completed"] and r["num_output_tokens"] == 3 for r in requests.values())
    transfers = rows("gpu_cluster.parquet")
    copy_bytes = 18564
    assert [t["bytes"] for t in transfers] == [copy_bytes * 20480, copy_bytes * 32768]
    owners = json.loads((raw / "run_meta.json").read_text())["comm_groups"]
    for transfer in transfers:
        assert transfer["kind"] == "pd_kv_pull" and transfer["recv_count"] == 1
    owner = owners[transfers[0]["recv_gid"]]
    assert owner["gid"] == transfers[1]["recv_gid"] and owner["count"] == 1
    owner_rank = owner["base"] - min(g["base"] for g in owners if g["owner_pool"] == "decode")
    assert requests[1]["prefix_cache_hit_tokens"] == requests[2]["prefix_cache_hit_tokens"] == 20480
    decode = rows("cost_log/worker_decode_0.parquet")
    direct = [(rank, g["prefill_tokens"]) for step in decode for rank, g in enumerate(step["groups"])
              if g["prefill_tokens"]]
    assert sorted(size for _, size in direct) == [64, 1024]
    assert (owner_rank, 64) in direct
    prefill = rows("cost_log/worker_prefill_0.parquet")
    assert [step["groups"][0]["prefill_tokens"] for step in prefill] == [8192, 8192, 4096, 8192, 4096]
    manifest = json.loads((raw / "cost_manifest/worker_prefill_0.json").read_text())["sections"][0]
    slot = next(i for i, s in enumerate(manifest["slots"]) if s["name"].endswith("prefix_broadcast"))
    payloads = [json.loads(step["slot_input"][slot])["bytes_per_peer"] for step in prefill]
    assert payloads == [0, 0, 0, 20480 * copy_bytes, 0]
    print(json.dumps(dict(completed=len(requests), prefill_iterations=len(prefill),
                          local_D_appends=sorted(size for _, size in direct),
                          transfer_bytes=[t["bytes"] for t in transfers], owner_rank=owner_rank,
                          nonzero_broadcasts=[n for n in payloads if n]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    check(parser.parse_args().raw)
