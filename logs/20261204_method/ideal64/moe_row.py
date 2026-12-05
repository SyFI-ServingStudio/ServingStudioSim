"""Publish each completed one-GPU measurement atomically for the prefill study."""

import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import time


def publish(m, times, counts, check, tile, torch):
    if m <= 8192:
        return
    args = dict(
        ep_size=1,
        num_tokens=m,
        hidden_size=7168,
        intermediate_size=5120,
        num_experts=384,
        num_shared_experts=1,
        top_k=4,
        activation_dtype="mxfp8_e4m3",
        weight_dtype="mxfp4_e2m1",
        per_slot_rows=json.dumps(counts, separators=(",", ":")),
    )
    args_key = hashlib.sha256(
        json.dumps(args, sort_keys=True, separators=(",", ":")).encode()
    ).digest()[:8]
    touched = sum(x > 0 for x in counts)
    flops = 6 * 7168 * 5120 * (4 * m + m)
    size = touched * 3 * 7168 * 5120 * 0.5 + 3 * 7168 * 5120 + 5 * m * (3 * 7168 + 2 * 5120)
    ms = statistics.median(times)
    stamp = int(time.time())
    source_sha = hashlib.sha256(
        Path("/opt/vibesim/profiling/runners/moe/mega_moe_deepgemm.py").read_bytes()
    ).hexdigest()
    row = dict(
        num_tokens=m,
        time_ms=ms,
        backend="deepgemm_sm100",
        activation_dtype=args["activation_dtype"],
        weight_dtype=args["weight_dtype"],
        profiler_run_at=stamp,
        tflops=flops / (ms * 1e9),
        memory_bandwidth_gbps=size / (ms * 1e6),
        args_hash=repr(args_key),
        min_expert_rows=min(counts),
        max_expert_rows=max(counts),
        source_commit="f7256d2baba75c18584c0f671dc38a06531a8220",
        profiler_stamp=datetime.datetime.fromtimestamp(stamp, datetime.timezone.utc).isoformat()
        + " CUDA graph replay / CUDA events / cold 256 MiB",
        gpu=torch.cuda.get_device_name(),
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        ep_size=1,
        num_experts=384,
        repetitions=len(times),
        min_ms=min(times),
        max_ms=max(times),
        tile_m=tile,
        max_reference_diff=check,
        runner_sha256=source_sha,
        per_slot_rows=args["per_slot_rows"],
    )
    out = Path("ep1_moe_large.csv")
    before = []
    if out.exists():
        with out.open() as f:
            before = [r for r in csv.DictReader(f) if int(r["num_tokens"]) != m]
    before.append(row)
    with out.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerows(sorted(before, key=lambda r: int(r["num_tokens"])))
    out.with_suffix(".tmp").replace(out)
