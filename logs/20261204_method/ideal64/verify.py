"""Validate the closed results and the explicit missing states without launching work."""

from collections import Counter
from math import isclose
from common import HERE, OLD, records, sha


def check():
    points = records(HERE / "points.csv")
    blocks = records(HERE / "blocks.csv")
    batch = records(HERE / "batch.csv")
    sources = records(HERE / "sources.csv")
    source_hashes = {r["run"]: r["sha256"] for r in sources if r["role"] == "实际输出与坐标"}
    assert Counter(r["N"] for r in points) == {"64": 64, "8": 8}
    assert sha(HERE / "source_points.csv") == sources[0]["sha256"]
    for r in points:
        if not r.get("ideal"):
            assert r["state"] in {"未归约", "无合格测点", "未达到"}
            continue
        parts = [
            b
            for b in blocks
            if all(b[k] == r[k] for k in ("N", "trace", "k", "layout", "target", "cohort"))
        ]
        assert len(parts) == 8 and sorted(int(p["rank"]) for p in parts) == list(range(1, 9))
        for side in ("real", "ideal"):
            assert isclose(sum(float(p[side]) for p in parts), float(r[side]), rel_tol=2e-6)
        for b in parts:
            if b["block"] in {"comm", "waiting/idle"}:
                assert float(b["ideal"]) == 0
        if r["N"] == "64":
            assert all(r[k] in source_hashes for k in ("run_lo", "run_hi"))
            assert all(p["real_label"] == "ESTIMATED EP64" for p in parts)
    by_run = {r["run"]: r for r in batch if r["copies"] == "1"}
    for b in batch:
        base = by_run[b["run"]]
        copies = int(b["copies"])
        for field in ("rows_step", "req_step", "logical_target_KV_bytes", "logical_draft_KV_bytes"):
            assert isclose(float(b[field]), copies * float(base[field]), rel_tol=1e-7)
        assert isclose(float(b["GF_per_output"]), float(base["GF_per_output"]), rel_tol=1e-7)
        assert b["source_sha256"] == source_hashes[b["run"]]
        assert b["ideal_timing"] == "单卡 B200 EP1"
        assert isclose(float(b["GF_per_output"]) / float(b["ideal_cost"]), float(b["effective_TF"]))
        assert int(b["actual_output_tokens"]) == int(b["copies"]) * int(b["source_output_tokens"])
        assert float(b["logical_target_KV_bytes"]) <= float(b["peak_logical_target_KV_bytes"])
    print("EP64 matched states:", dict(Counter(r["state"] for r in points if r["N"] == "64")))
    print("Closed inputs and scaled batches:", dict(Counter(r["copies"] for r in batch)))
    large = HERE / "ep1_moe_large.csv"
    if large.exists():
        newer = records(large)
        original = records(OLD / "ep1_moe_measured.csv")
        # 55 was the row count when the old study froze this file; the m4-pricing rerun regenerated it
        # (195 rows, committed in 154c9e70). Pin the committed file by row count and content hash.
        assert len(original) == 195 and sha(OLD / "ep1_moe_measured.csv") == "0217278e331b55b7e60d2585b5f188e62b02b8b9148e4c92add58984e0c96ccf"
        assert set(original[0]) <= set(newer[0])
        assert {12288, 16384, 24576, 32768, 49152, 65536} <= {int(r["num_tokens"]) for r in newer}
        for row in newer:
            assert int(row["ep_size"]) == 1 and int(row["num_experts"]) == 384
            assert float(row["max_reference_diff"]) < 0.002
        print("Published EP1 M:", [r["num_tokens"] for r in newer])


if __name__ == "__main__":
    check()
