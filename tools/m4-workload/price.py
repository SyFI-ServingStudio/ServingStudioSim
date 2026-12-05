"""Price every extracted rank-step's MSA2 attention and indexer leaves with B200 kernel rows (simulator kernel-query).

Mirrors the sim's pricing of one layer on one rank:
- decode/verify attention: `sparse_shared_kv_mqa_attention` (split_decode | triton, best per point),
  rows_per_request 9, one launch: num_rows = verify rows, context_len = mean request context
  (worklet minimax_m4_attn_tp eval_attention);
- prefill attention: one launch per chunk, best of triton | trtllm_selected_pages | sm100_paged_umma (rows_per_request 0), (append, prefix + append);
- indexer (op compressed_block_indexer, B200 config of its test): decode logits (`dsa_paged_mqa_logits_decode`
  deepgemm_fp4, next_n 9, batch = requests, keys = mean ctx / 4), decode block max (`candidate_block_max`,
  rows, mean ctx), decode top-k (`deep_select_topk`, rows, blocks = keys / 4); prefill logits / block max / top-k
  on the step's prefill chunk (rows = all prefill rows of the rank-step, equivalent context, mean blocks per row).
  The small leaves (q/k quant, compressor, metadata) are not priced: they are not this lane's targets.
Heads per rank: TP8 16, DP8 128 (attention); the indexer always 16 heads (replicated on TP ranks).

Usage: price.py OUT_DIR --dep tp8|dp8   (reads/writes OUT_DIR/{steps,prefill}.parquet -> priced_*.parquet)
"""
import argparse
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kq import eval_points  # noqa: E402

GPU = "NVIDIA B200"
RATIO, BLOCK, TOPK = 4, 16, 128


def attn_cfg(heads, rows_per_request, backends):
    return dict(backends=backends, gpu_name=GPU, num_q_heads=heads, qk_dim=256, rope_dim=64, v_dim=192,
                block_size=BLOCK, top_k_blocks=TOPK, rows_per_request=rows_per_request,
                q_dtype="fp8_e4m3", kv_dtype="fp8_e4m3")


IDX_LOGITS_DEC = dict(backends=["deepgemm_fp4"], gpu_name=GPU, next_n=9, max_model_len=(1 << 20) // RATIO,
                      num_heads=16, head_dim=128, block_size=64, q_dtype="mxfp4_e2m1", cache_dtype="mxfp4_e2m1",
                      scale_dtype="mxfp4_e2m1", weight_dtype="bf16", output_dtype="bf16", context_mode="uniform",
                      page_mapping="unique_scattered", cache_format="page_planar_fp4_ue8m0_scale",
                      clean_logits=False)
IDX_LOGITS_PRE = dict(backends=["deepgemm_sm100"], gpu_name=GPU, compress_ratio=RATIO, num_heads=16, head_dim=128,
                      dtype="mxfp4_e2m1", max_context_len=1 << 20)
IDX_BLOCKMAX = dict(backends=["tilelang"], gpu_name=GPU, compress_ratio=RATIO, block_size=BLOCK // RATIO,
                    dtype="bf16", max_context_len=1 << 20)
IDX_TOPK = dict(backends=["deep_select"], gpu_name=GPU, top_k=TOPK, dtype="bf16", max_row_len=(1 << 20) // BLOCK)


def floor_sum(n, r):
    """sum_{x=0}^{n} floor(x / r)."""
    m = n // r
    return r * m * max(m - 1, 0) // 2 + m * (n - m * r + 1)


def chunk_work(pieces):
    """(rows, equivalent context, mean compressed keys per row) of one chunk of (n rows, last position) pieces
    (deepseek_v41_deepinfer_indexer::ChunkWork, no cap)."""
    q = sum(n for n, _ in pieces)
    weighted = sum(n * (2 * last + 1 - n) for n, last in pieces)
    ctx = max(-(-(q * (q - 1) + weighted) // (2 * q)), q)
    keys = sum(floor_sum(last, RATIO) - floor_sum(last - n, RATIO) for n, last in pieces)
    return q, ctx, keys // q


def priced(kind, cfg, pts):
    """Evaluate unique points once; return time_ms per input point (and max coverage bits)."""
    if not pts:
        return np.zeros(0), 0
    keys = sorted(set(tuple(sorted(p.items())) for p in pts))
    res = eval_points(kind, cfg, [dict(k) for k in keys])
    tmap = {k: r[0] for k, r in zip(keys, res)}
    cov = max(r[1] for r in res)
    return np.array([tmap[tuple(sorted(p.items()))] for p in pts]), cov


def rnd(x, g):
    """Round a coordinate to a grid of relative step g (keeps kernel-query calls few; error << kernel noise)."""
    if x <= 0:
        return 0
    e = math.floor(math.log2(x))
    step = max(1, int(2 ** e * g))
    return int(round(x / step) * step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--dep", choices=["tp8", "dp8"], required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    heads = 16 if a.dep == "tp8" else 128
    steps = pq.read_table(out / "steps.parquet").to_pylist()
    pre = duckdb.sql(f"select step, list(prefix) p, list(append) a from '{out}/prefill.parquet' group by step").fetchall()
    pre = {s: list(zip(p, a_)) for s, p, a_ in pre}
    covs = {}
    # decode
    dsteps = [s for s in steps if s["dec_reqs"] > 0]
    G = 1 / 64
    att = [dict(num_rows=s["dec_rows"], context_len=rnd(s["ctx_mean"], G)) for s in dsteps]
    t_att, covs["attn_dec"] = priced("sparse_shared_kv_mqa_attention", attn_cfg(heads, 9, ["split_decode", "triton"]), att)
    lg = [dict(batch_size=s["dec_reqs"], context_len=max(rnd(s["ctx_mean"], G) // RATIO, 1)) for s in dsteps]
    t_lg, covs["idx_dec_logits"] = priced("dsa_paged_mqa_logits_decode", IDX_LOGITS_DEC, lg)
    bm = [dict(num_queries=s["dec_rows"], context_len=rnd(s["ctx_mean"], G)) for s in dsteps]
    t_bm, covs["idx_dec_blockmax"] = priced("candidate_block_max", IDX_BLOCKMAX, bm)
    tk = [dict(num_rows=s["dec_rows"], row_len=max(-(-(rnd(s["ctx_mean"], G) // RATIO) // (BLOCK // RATIO)), 1))
          for s in dsteps]
    t_tk, covs["idx_dec_topk"] = priced("deep_select_topk", IDX_TOPK, tk)
    for s, a1, a2, a3, a4 in zip(dsteps, t_att, t_lg, t_bm, t_tk):
        s.update(t_attn_dec=a1, t_idx_dec=a2 + a3 + a4, t_idx_dec_logits=a2, t_idx_dec_blockmax=a3, t_idx_dec_topk=a4)
    # prefill: per-chunk attention, per-step indexer chunk
    rows_out = []
    psteps = [s for s in steps if s["pre_reqs"] > 0]
    chunks = []
    for s in psteps:
        for p, n in pre[s["step"]]:
            if n == 1 and p > 0:  # vLLM treats a 1-token extend as a decode (arch contract runs_as_decode)
                continue
            chunks.append((s["step"], p, n))
    patt = [dict(num_rows=n, context_len=rnd(p + n, G)) for _, p, n in chunks]
    t_patt, covs["attn_pre"] = priced("sparse_shared_kv_mqa_attention", attn_cfg(heads, 0, ["triton", "trtllm_selected_pages", "sm100_paged_umma"]), patt)
    for (st, p, n), t in zip(chunks, t_patt):
        rows_out.append(dict(step=st, prefix=p, append=n, t_attn_pre=float(t)))
    cw = {}
    for st, p, n in chunks:
        cw.setdefault(st, []).append((n, p + n))
    idx_pts = {st: chunk_work(pcs) for st, pcs in cw.items()}
    sts = list(idx_pts)
    plg = [dict(num_queries=idx_pts[s][0], context_len=rnd(idx_pts[s][1], G)) for s in sts]
    t_plg, covs["idx_pre_logits"] = priced("mqa_logits_prefill_chunk", IDX_LOGITS_PRE, plg)
    t_pbm, covs["idx_pre_blockmax"] = priced("candidate_block_max", IDX_BLOCKMAX,
                                             [dict(num_queries=d["num_queries"], context_len=d["context_len"]) for d in plg])
    t_ptk, covs["idx_pre_topk"] = priced("deep_select_topk", IDX_TOPK,
                                         [dict(num_rows=idx_pts[s][0],
                                               row_len=max(-(-rnd(idx_pts[s][2], G) // (BLOCK // RATIO)), 1)) for s in sts])
    pidx = {s: (a1, a2, a3) for s, a1, a2, a3 in zip(sts, t_plg, t_pbm, t_ptk)}
    patt_by_step = {}
    for r in rows_out:
        patt_by_step[r["step"]] = patt_by_step.get(r["step"], 0.0) + r["t_attn_pre"]
    for s in steps:
        s.setdefault("t_attn_dec", 0.0)
        s.setdefault("t_idx_dec", 0.0)
        for k in ("t_idx_dec_logits", "t_idx_dec_blockmax", "t_idx_dec_topk"):
            s.setdefault(k, 0.0)
        s["t_attn_pre"] = patt_by_step.get(s["step"], 0.0)
        lg_, bm_, tk_ = pidx.get(s["step"], (0.0, 0.0, 0.0))
        s.update(t_idx_pre=lg_ + bm_ + tk_, t_idx_pre_logits=lg_, t_idx_pre_blockmax=bm_, t_idx_pre_topk=tk_)
        if s["step"] in idx_pts:
            s["idx_pre_rows"], s["idx_pre_ctx"], s["idx_pre_keys_per_row"] = idx_pts[s["step"]]
        else:
            s["idx_pre_rows"] = s["idx_pre_ctx"] = s["idx_pre_keys_per_row"] = 0
    pq.write_table(pa.Table.from_pylist(steps), out / "priced_steps.parquet")
    pq.write_table(pa.Table.from_pylist(rows_out) if rows_out else pa.table({}), out / "priced_prefill.parquet")
    print(out, "coverage bits (1 extrapolated, 4 no coverage):", covs)


if __name__ == "__main__":
    main()
