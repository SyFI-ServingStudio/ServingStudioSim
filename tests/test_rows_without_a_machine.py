"""The rows of a GPU without a machine (``common::gpu::has_machine``) cannot be measured again, and the simulator fits its kernels
without the grid points that have no row, so a lost row would only move prices: the count per kernel is held here."""

import sqlite3

from profiling.db import layout

GB200_ROWS = {
    "all_reduce": 19,
    "all_reduce_fusion": 104,
    "batched_gemm": 136,
    "dsa_index_cache_append": 70,
    "dsa_mqa_logits_prefill": 474,
    "dsa_paged_mqa_logits_decode": 698,
    "dsa_persistent_topk_decode": 3120,
    "dsa_sparse_mla_attention": 629,
    "dsa_sparse_mla_prefill": 1084,
    "dsa_topk_prefill": 412,
    "elementwise": 746,
    "flashinfer_attn_rect": 384,
    "gdn_causal_conv_decode": 13,
    "gdn_causal_conv_prefill": 144,
    "gemm_fp32_output": 150,
    "kda_chunk_prefill": 512,
    "kda_recoverssm_verify": 172,
    "mla_cache_append": 70,
    "nvfp4_fused_moe": 1232,
    "nvfp4_quant": 68,
    "rms_norm": 252,
    "sigmoid_gated_rms_norm": 50,
    "silu_and_mul": 204,
    "single_gemm": 1524,
    "sparse_mla_shard_q": 48,
    "static_fp8_quant": 68,
}


def test_no_gb200_row_is_lost():
    counts = {}
    for path in layout.kind_files(layout.configured_root()):
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            query = f"SELECT count(*) FROM {path.stem} WHERE gpu_name = 'NVIDIA GB200'"
            if count := db.execute(query).fetchone()[0]:
                counts[path.stem] = count
    assert counts == GB200_ROWS
