"""Compute matched single-device costs, replay diagnostics and window ledgers."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import numpy as np
import pyarrow.parquet as pq
from predict import HERE, STEP2, WORK, predict
from select_points import read, dec_name
from prefill import LO, HI

P = [
    "MoE",
    "GEMM",
    "index logits",
    "index select",
    "MSA2 attention",
    "collectives",
    "KV / norm / other",
    "prefix tier reads",
    "rank_wait",
    "stage_bubble",
    "pipe_transfer_only",
    "idle",
]
D = ["MoE", "dense GEMM", "attention", "indexer", "draft", "comm", "other", "waiting/idle"]


def category(s):
    n, k = s["name"], s["kind"]
    if ".draft." in n or ".aux_gather." in n:
        return "draft"
    if ".moe_layers.moe." in n:
        return "MoE"
    if ".indexer." in n:
        return "indexer"
    if k == "sparse_shared_kv_mqa_attention":
        return "attention"
    if "gemm" in k:
        return "dense GEMM"
    if (
        any(x in k for x in ("all_reduce", "all_gather", "reduce_scatter"))
        or "batch_sharded_" in n
        and "sample" not in n
    ):
        return "comm"
    return "other"


def weights(sec):
    cats = D
    coeff = np.zeros((len(sec["slots"]), len(cats)))

    def visit(i, w):
        op, v = next(iter(sec["nodes"][i].items()))
        if op == "Leaf":
            coeff[v, cats.index(category(sec["slots"][v]))] += w
            return
        children = range(v["children"]["start"], v["children"]["end"])
        if op == "Scale":
            w *= v["n"]
        elif op in ("Parallel", "Max"):
            assert v["overlap"] == 1
            w /= len(children)
        else:
            assert op == "Sum"
        for j in children:
            visit(j, w)

    visit(0, 1.0)
    return coeff


def source_raw(run):
    raw = run / "raw"
    sec = json.loads(next((raw / "cost_manifest").glob("*.json")).read_text())["sections"][0]
    return sec, next((raw / "cost_log").glob("*.parquet"))


def sampled_real_block(name, block):
    """Check an inversion using exactly the same sample on both sides."""
    sec, path = source_raw(WORK / "decode" / name)
    coeff = weights(sec)[:, D.index(block)]
    total = 0.0
    for batch in pq.ParquetFile(path).iter_batches(columns=["wall_start_ms", "slot_time_ms"]):
        start = batch[0].to_numpy()
        pick = (start >= LO) & (start < HI)
        times = batch[1].flatten().to_numpy().reshape(len(batch), -1)
        total += (times[pick] @ coeff).sum()
    return 8 * 71 * total / int(POINTS[name]["exact_window_output_tokens"])


def decode_cases(run, k):
    assert (run / "verified").exists()
    sec, path = source_raw(run)
    tbl = pq.read_table(path, columns=["iter_id", "wall_start_ms", "total_time_ms", "groups"])
    rows = tbl.take(np.flatnonzero((tbl[1].to_numpy() >= LO) & (tbl[1].to_numpy() < HI))).to_pylist()
    cases = []
    hist = Counter()
    queries = 0
    for r in rows:
        pairs = []
        pre = []
        for g in r["groups"]:
            pr = list(zip(g["prefill_prefix_lens"], g["prefill_append_lens"], strict=True))
            pre.extend(pr)
            if k:
                dp = json.loads(g["speculative_geometry"])["decode"]
                assert sum(a - b for a, b in dp) == g["decode_kv_total"]
            else:
                dp = [[a, 1] for a in g["decode_kv_lens"]]
                assert sum(a for a, b in dp) == g["decode_kv_total"]
            assert len(dp) == g["decode_request_count"]
            pairs.extend(dp)
        queries += sum(b for _, b in pairs)
        if not pre:
            hist[len(pairs)] += 1
        cases.append(dict(groups=[dict(prefill_chunk_pairs=pre, decode_requests=pairs)]))
    return cases, rows, hist, queries


def price(job):
    stage, name = job
    assert stage == "decode"
    src = WORK / stage / name
    out = WORK / "decode_prices" / stage / name
    if (out / "result.json").exists():
        return
    cats = D
    point = POINTS[name]
    k = int(point["k"])
    cases, rr, hist, queries = decode_cases(src, k)
    expected = BINS[name]
    assert hist == {int(x["batch"]): int(x["samples"]) for x in expected}
    # Reconcile to the upstream pure-step reduction before including mixed arrivals.
    n = sum(hist.values())
    assert n == int(point["decode_step_samples"])
    pure = sum(int(x["samples"]) * float(x["step_ms"]) for x in expected) / n
    assert abs(pure - float(point["step_ms"])) < 1e-5
    usage = json.loads((src / "usage.json").read_text())
    sec, _ = source_raw(src)
    denominator = int(point["exact_window_output_tokens"])
    real = dict(zip(cats, np.array(usage["slot_ms"]) @ weights(sec) * 8 / denominator))
    assert sum(real.values()) <= 8 * usage["busy_ms"] / denominator + 1e-4
    real["waiting/idle"] = float(point["gpu_ms_output"]) - sum(real.values())
    fac = 71 / denominator
    indices = np.arange(len(cases))
    audit = dict(
        source_denominator=denominator,
        sampled=len(rr),
        sample_decode_queries=queries,
        max_ideal_batch=max(
            sum(b for _, b in c["groups"][0]["decode_requests"])
            + sum(q for _, q in c["groups"][0]["prefill_chunk_pairs"])
            for c in cases
        ),
        idle_gpu_ms_token=8 * (HI - LO - usage["busy_ms"]) / denominator,
        pure_step_samples=n,
        pure_step_ms=pure,
        sampled_real_total=float(point["gpu_ms_output"]),
        busy_sample_error_pct=100 * (71 * sum(r["total_time_ms"] for r in rr) / usage["busy_ms"] - 1),
    )
    # The grid bound must cover the largest replayed batch, so it prices on grid.
    predict(out, cases, k, max(8192, audit["max_ideal_batch"]))
    sec, path = source_raw(out)
    assert json.loads((out / "raw/prediction_provenance.json").read_text())["gpu_count"] == 1
    moe = next(s["kernel_config"] for s in sec["slots"] if s["kind"] == "mega_moe")
    assert moe["ep_size"] == 1 and moe["num_experts"] == 384
    assert not any(
        s["kind"] in ("all_reduce", "row_all_gather", "moe_ep_reduce_scatter", "fixed_collective")
        for s in sec["slots"]
    )
    coeff = weights(sec)
    value = np.zeros(len(cats))
    est = value.copy()
    outside = value.copy()
    even = value.copy()
    leaf = np.zeros(len(coeff))
    leaf_est = leaf.copy()
    leaf_out = leaf.copy()
    i = 0
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["slot_time_ms", "slot_coverage", "total_time_ms"], batch_size=512
    ):
        arr = batch[0].flatten().to_numpy().reshape(len(batch), -1)
        flag = batch[1].flatten().to_numpy().reshape(arr.shape)
        assert not np.any((arr > 0) & ((flag & 6) != 0))
        parts = arr @ coeff
        np.testing.assert_allclose(parts.sum(axis=1), batch[2].to_numpy(), rtol=2e-5, atol=0.001)
        value += parts.sum(axis=0)
        even += parts[indices[i : i + len(batch)] % 2 == 0].sum(axis=0)
        i += len(batch)
        leaf += arr.sum(axis=0, dtype=float)
        leaf_est += np.where(flag & 8, arr, 0).sum(axis=0, dtype=float)
        leaf_out += np.where(flag & 1, arr, 0).sum(axis=0, dtype=float)
    assert i == len(cases)
    value *= fac
    est = leaf_est @ coeff * fac
    outside = leaf_out @ coeff * fac
    audit["split_half_delta_pct"] = 100 * abs((2 * even * fac).sum() - value.sum()) / value.sum()
    audit["cases"] = len(cases)
    kernels = []
    for j, s in enumerate(sec["slots"]):
        scale = coeff[j].sum() * fac
        if leaf[j] > 0:
            kernels.append(
                dict(
                    slot=s["name"],
                    kind=s["kind"],
                    block=category(s),
                    value=leaf[j] * scale,
                    estimated=leaf_est[j] * scale,
                    outside=leaf_out[j] * scale,
                )
            )
    result = dict(
        real=real,
        ideal=dict(zip(cats, value)),
        estimated=dict(zip(cats, est)),
        outside=dict(zip(cats, outside)),
        audit=audit,
        kernels=kernels,
    )
    (out / "result.json").write_text(json.dumps(result, allow_nan=False))
    print(stage, name, round(sum(real.values()), 3), round(value.sum(), 3), flush=True)


POINTS = {dec_name(r): r for r in read(STEP2 / "points.csv")}
BINS = defaultdict(list)
for _r in read(STEP2 / "step_by_batch.csv"):
    BINS[dec_name(_r)].append(_r)

if __name__ == "__main__":
    rows = read(HERE / "selection.csv")
    jobs = {
        (r["stage"], r[k])
        for r in rows
        if r["run_lo"] and r["stage"] in sys.argv[1:]
        for k in ("run_lo", "run_hi")
    }
    # Combined with up to seven observer sims, this job never exceeds ten.
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(price, sorted(jobs, key=lambda job: -int(POINTS[job[1]]["decode_step_samples"]))))
