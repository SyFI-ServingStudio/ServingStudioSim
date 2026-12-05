"""Inspect coverage in the upstream ideal logs without repricing any kernel."""

import json
import sys
import sqlite3
from functools import lru_cache

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from predict import STEP1
from select_points import read

sys.path.insert(0, str(STEP1))
from ledger import GROUPS, matrix, weights


def resolved(value):
    return value["value"] if isinstance(value, dict) and "value" in value else value


def check_anchor():
    points = STEP1 / "ideal_points.csv"
    closed = STEP1 / "ideal_closed_loop_points.csv"
    assert points.stat().st_mtime_ns >= closed.stat().st_mtime_ns

    def coordinates(table):
        return {(r["trace"], r["point"], r["c_lo"], r["c_hi"], r["weight_hi"]) for r in read(table)}

    assert coordinates(points) == coordinates(closed), (
        "packed costs have not yet followed the new closed-loop points"
    )


@lru_cache(maxsize=None)
def upstream_coverage(name):
    run = STEP1 / name
    cfg = yaml.safe_load((STEP1 / "presets_verified" / ("ideal_" + run.name + ".yaml")).read_text())
    group = cfg["pools"]["stage"]["groups"][0]
    assert group["arch"]["max_batch_tokens"] == group["worker"]["max_batch_tokens"] == 65536
    assert group["arch"]["pp_size"] == 1 and group["worker"]["gpu_time_multiplier"] == 0.125
    assert not any(k.startswith(("dram_", "ssd_")) for k in group["worker"])
    assert (STEP1 / "runs_verified/ideal" / run.name / "success").exists()
    (file,) = list((run / "raw/cost_log").glob("*.parquet"))
    sec = json.loads((run / "raw/cost_manifest" / (file.stem + ".json")).read_text())["sections"][0]
    coeff = weights(sec)
    tokens = 0.0
    extrap = np.zeros(len(GROUPS))
    for batch in pq.ParquetFile(file).iter_batches(
        batch_size=256,
        columns=["wall_start_ms", "total_time_ms", "groups", "slot_time_ms", "slot_coverage"],
    ):
        tokens += batch[2].flatten().field("prefill_tokens").to_numpy().sum()
        cost = matrix(batch[3])
        marked = (matrix(batch[4]) & 1) != 0
        extrap += (cost * marked).sum(axis=0) @ coeff
    return dict(zip(GROUPS, extrap * 1000 / tokens))


def verify_owner(run):
    previous = STEP1 / "wide_previous_anchors"
    receipt = previous / "coordinates.json"
    if receipt.exists() and [run.parent.name, run.name] in json.loads(receipt.read_text()):
        assert (previous / run.parent.name / run.name / "success").exists(), (
            f"{run.name} is awaiting the 16K-anchor replacement"
        )
    (manifest,) = list((run / "raw/cost_manifest").glob("*.json"))
    slots = json.loads(manifest.read_text())["sections"][0]["slots"]
    cap = min(s["kernel_config"]["max_tokens_per_rank"] for s in slots if s["kind"] == "mega_moe")
    assert cap >= 8192, f"{run.name} still uses a truncated owner grid ({cap})"
    width = 8 if "_g8_" in run.name else 4
    groups = [
        s["kernel_config"]["max_tokens_per_rank"] for s in slots if s["kind"] == "compress_state_prefill"
    ]
    assert max(groups) >= width * 8192, f"{run.name} still uses the old projection grid"


def gemm_components(name, packed):
    """Resolve a GEMM inversion to Q/KV, output projection, FFN and LM head."""
    root = STEP1 if packed else STEP1 / "runs_verified"
    run = root / name
    files = sorted((run / "raw/cost_log").glob("*.parquet"))
    out = {}
    token_total = 0.0
    for file in files:
        sec = json.loads((run / "raw/cost_manifest" / (file.stem + ".json")).read_text())["sections"][0]
        coeff = weights(sec)[:, GROUPS.index("GEMM")]
        slot_sum = np.zeros(len(coeff))
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=512, columns=["wall_start_ms", "total_time_ms", "groups", "slot_time_ms"]
        ):
            start, ms = batch[0].to_numpy(), batch[1].to_numpy()
            over = np.maximum(0.0, np.minimum(start + ms, 10800000) - np.maximum(start, 3600000))
            w = np.ones(len(ms)) if packed else np.divide(over, ms, out=np.zeros_like(ms), where=ms > 0)
            slot_sum += (matrix(batch[3]) * w[:, None]).sum(axis=0) * coeff
            token_total += (
                np.repeat(w, np.diff(batch[2].offsets.to_numpy()))
                @ batch[2].flatten().field("prefill_tokens").to_numpy()
            )
        for slot, ms in zip(sec["slots"], slot_sum):
            if not ms:
                continue
            part = slot["name"].rsplit(".", 1)[-1]
            if part in ("q_proj", "kv_index_proj", "qkv_index_proj"):
                part = "Q/KV and index projections"
            out[part] = out.get(part, 0) + ms
    return {k: v * (1000 if packed else 8000) / token_total for k, v in out.items()}
