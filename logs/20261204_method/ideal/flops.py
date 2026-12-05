"""Useful target-model matrix FLOPs from unsharded per-request causal geometry."""

from collections import Counter
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
from predict import HERE, WORK, STEP1, RUNTIME
from prefill import LO, HI
from select_points import read, write

CFG = json.loads((RUNTIME / "model/config/minimax_m4.json").read_text())
H = CFG["hidden_size"]
F = CFG["moe_intermediate_size"]
L = CFG["num_hidden_layers"]
ND = CFG["first_k_dense_replace"]
NM = L - ND
QH = CFG["num_attention_heads"]
DI = CFG["index_head_dim"]
IH = CFG["index_n_heads"]
HD = CFG["head_dim"]
V = CFG["v_head_dim"]
WINDOW = CFG["sparse_topk_blocks"] * CFG["sparse_block_size"]
NEXP = CFG["n_routed_experts"]
TOP = CFG["num_experts_per_tok"]
VOCAB = CFG["vocab_size"]
QKV = QH * HD + HD + IH * DI + DI
FIELDS = ("routed", "shared", "router", "dense_ffn", "qkv", "o_proj", "lm_head", "attention", "index_logits")
BLOCKS = {
    "MoE": ("routed", "shared", "router"),
    "GEMM": ("qkv", "o_proj", "dense_ffn", "lm_head"),
    "attention": ("attention",),
    "indexer": ("index_logits",),
}


def useful(geo, layers=(L, NM, ND, 1)):
    rows, logits, selected, context = geo
    att, moe, dense, head = layers
    return dict(
        zip(
            FIELDS,
            [
                rows * moe * TOP * 6 * H * F,
                rows * moe * CFG["n_shared_experts"] * 6 * H * F,
                rows * moe * 2 * H * NEXP,
                rows * dense * 6 * H * CFG["intermediate_size"],
                rows * att * 2 * H * QKV,
                rows * att * 2 * H * QH * V,
                logits * head * 2 * H * VOCAB,
                selected * att * 2 * QH * (HD + V),
                context / CFG["index_compress_ratio"] * att * 2 * IH * DI,
            ],
        )
    )


def stage_layers(file):
    sec = json.loads(file.read_text())["sections"][0]
    slots = sec["slots"]
    n = sec["nodes"]
    by_name = Counter()

    def walk(i, repeat):
        op, v = next(iter(n[i].items()))
        if op == "Leaf":
            by_name[slots[v]["name"]] += repeat
        else:
            assert op in ("Scale", "Sum")
            for j in range(v["children"]["start"], v["children"]["end"]):
                walk(j, repeat * v.get("n", 1))

    walk(0, 1)
    return tuple(
        sum(v for n, v in by_name.items() if n.endswith(s))
        for s in (".attn.qkv_index_proj", ".moe.mega_moe", ".mlp.gate_up", ".epilogue.lm_head")
    )


def prefill_geom(name):
    packed = name.startswith("ideal_reference/packed/")
    run = STEP1 / name if packed else STEP1 / "runs_verified" / name
    paths = sorted((run / "raw/cost_log").glob("*.parquet"))
    # Cache on upstream artifact identity; reruns use the same directory names.
    stamps = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    cache = WORK / "flops_prefill" / name / "geometry.json"
    if cache.exists():
        doc = json.loads(cache.read_text())
        if doc["source"] == [list(x) for x in stamps]:
            return doc
    assert paths and ((run / "packed-cost.json").exists() if packed else (run / "success").exists())
    work = Counter()
    ledger = []
    layer_sum = np.zeros(4)
    for path in paths:
        layers = (
            stage_layers(run / "raw/cost_manifest" / (path.stem + ".json"))
            if len(paths) > 1
            else (L, NM, ND, 1)
        )
        layer_sum += layers
        geo = np.zeros(4)
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1024, columns=["wall_start_ms", "total_time_ms", "groups"]
        ):
            start, ms = batch[0].to_numpy(), batch[1].to_numpy()
            overlap = np.maximum(0.0, np.minimum(HI, start + ms) - np.maximum(LO, start))
            frac = np.divide(overlap, ms, out=np.zeros_like(ms), where=ms > 0)
            if packed:
                frac = np.ones(len(start))
            if not frac.any():
                continue
            groups = batch[2]
            g = groups.flatten()
            app = g.field("prefill_append_lens")
            q = app.flatten().to_numpy().astype("float64")
            p = g.field("prefill_prefix_lens").flatten().to_numpy().astype("float64")
            weight = np.repeat(
                np.repeat(frac, np.diff(groups.offsets.to_numpy())), np.diff(app.offsets.to_numpy())
            )
            short = np.clip(WINDOW - p, 0, q)
            geo += [
                weight @ q,
                weight.sum(),
                weight @ (short * (p + (short + 1) / 2) + (q - short) * WINDOW),
                weight @ (q * (p + (q + 1) / 2)),
            ]
        for k, v in useful(geo, layers).items():
            work[k] += v
        ledger.append(geo)
    np.testing.assert_array_equal(layer_sum, [L, NM, ND, 1])
    g = np.mean(ledger, axis=0)
    doc = dict(source=stamps, geo=g.tolist(), per_token={k: v / g[0] for k, v in work.items()})
    cache.parent.mkdir(exist_ok=True, parents=True)
    cache.write_text(json.dumps(doc))
    return doc


def per_endpoint(st, name):
    if st == "prefill":
        doc = prefill_geom(name)
        return doc["per_token"], 1.0, doc["geo"]
    u = json.loads((WORK / "decode" / name / "usage.json").read_text())
    g = u["geom"]
    den = DECODE_DEN[name]
    return {k: v / den for k, v in useful(g).items()}, g[0] / den, g


DECODE_DEN = {r["run"]: float(r["source_denominator"]) for r in read(HERE / "decode_runs.csv")}


def main():
    bars = read(HERE / "bars.csv")
    cells = read(HERE / "blocks.csv")
    times = {}
    key = lambda r: tuple(r[k] for k in ("stage", "trace", "cohort", "k", "point", "layout"))
    for r in cells:
        times.setdefault(key(r), {})[r["block"]] = r
    out = []
    counts = []
    cache = {}
    for r in bars:
        if not r["real"]:
            continue
        st = r["stage"]
        for side in ("real", "ideal"):
            p = "" if side == "real" else "ideal_"
            a, b, w = r[p + "run_lo"], r[p + "run_hi"], float(r[p + "weight_hi"])
            for n in set([a, b]):
                if (st, n) not in cache:
                    cache[st, n] = per_endpoint(st, n)
            la, ra, ga = cache[st, a]
            lb, rb, gb = cache[st, b]
            work = {k: la[k] * (1 - w) + lb[k] * w for k in FIELDS}
            rows = ra * (1 - w) + rb * w
            base = {k: r[k] for k in ("stage", "trace", "cohort", "k", "point", "layout")}
            base.update(side=side, run_lo=a, run_hi=b, weight_hi=w)
            counts.append(
                dict(
                    **base,
                    executed_rows_per_unit_token=rows,
                    **{k + "_GF_per_executed_row": v / rows / 1e9 for k, v in work.items()},
                    total_GF_per_executed_row=sum(work.values()) / rows / 1e9,
                    total_GF_per_unit_token=sum(work.values()) / 1e9,
                )
            )
            secs = float(r[side]) / (1e6 if st == "prefill" else 1e3)
            # Contributions share one denominator and add to total. Local rates
            # have the corresponding block's charged GPU time as their denominator.
            for block, ks in dict(**BLOCKS, total=FIELDS).items():
                fb = sum(work[k] for k in ks)
                if block == "total":
                    local_secs = secs
                else:
                    timing_names = (
                        {
                            "MoE": ["MoE"],
                            "GEMM": ["GEMM"],
                            "attention": ["MSA2 attention"],
                            "indexer": ["index logits", "index select"],
                        }
                        if st == "prefill"
                        else {
                            "MoE": ["MoE"],
                            "GEMM": ["dense GEMM"],
                            "attention": ["attention"],
                            "indexer": ["indexer"],
                        }
                    )[block]
                    local_secs = sum(float(times[key(r)][n][side]) for n in timing_names) / (
                        1e6 if st == "prefill" else 1e3
                    )
                tf = fb / secs / 1e12
                local = fb / local_secs / 1e12 if local_secs else None
                out.append(
                    dict(
                        **base,
                        block=block,
                        GF_per_unit_token=fb / 1e9,
                        charged_gpu_s_per_unit_token=secs,
                        block_gpu_s_per_unit_token=local_secs,
                        tflops_gpu_contribution=tf,
                        pct_fp8_peak=100 * tf / 4500,
                        pct_tight_mma=100 * tf / 4160,
                        block_local_tflops_gpu=local,
                        local_pct_fp8_peak=local / 45 if local else None,
                        local_pct_tight_mma=local / 41.6 if local else None,
                    )
                )
    endpoints = []
    for (stage, name), (work_per_unit, rows, geo) in sorted(cache.items()):
        ledger = WORK / "decode" / name / "usage.json"
        if stage == "prefill":
            run = STEP1 / "runs_verified" / name
            if name.startswith("ideal_reference/packed/"):
                ledger = STEP1 / name / "packed-cost.json"
                expected = json.loads(ledger.read_text())["metrics"]["executed_tokens"]
            else:
                ledger = run / ("pp-detail.json" if name.startswith("pp4k/") else "detail.json")
                expected = json.loads(ledger.read_text())["executed_tokens"]
            np.testing.assert_allclose(expected, geo[0], rtol=2e-6, err_msg=name)
        endpoints.append(
            dict(
                stage=stage,
                run=name,
                ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
                rows=geo[0],
                logits_rows=geo[1],
                sum_capped_context=geo[2],
                sum_context=geo[3],
                mean_capped_context=geo[2] / geo[0],
                mean_context=geo[3] / geo[0],
            )
        )
    write(HERE / "endpoint_geometry.csv", endpoints)
    write(HERE / "useful_flops.csv", counts)
    write(HERE / "tflops.csv", out)


if __name__ == "__main__":
    main()
