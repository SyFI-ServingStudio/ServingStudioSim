# Neuron L1 contract for Amazon Ergo (FP8 experts) on Trainium2 (LNC2)

Kinds the `ergo_neuron_fp8` arch asks for. Conventions as in `doc/pr/trn2-glm53-flash/L1_CONTRACT.md`
(`gpu_name` = `AWS Trainium2 LNC2`, backends `neuron_<impl>`, shapes per rank, time = device ms of one call on one
LNC2 core, imported never profiled). Default impl `est` (backend `neuron_est`).

| kind | shape args | config args | grid | what one call is |
|---|---|---|---|---|
| `gqa_proj` | num_tokens | hidden_size, num_q_heads, num_kv_heads, head_dim, dtype, weight_dtype | GQA_ROWS 1..32768 | input norm, wqkv (local q heads + kv head), q/k norm, RoPE, o_proj partial, KV write |
| `gqa_decode` | batch_size, context_len | num_q_heads, num_kv_heads, head_dim, window, dtype | DECODE_ROWS 1..1024 x GQA_CONTEXT 128..1M | decode attention core over each row's KV (window, or the rank's CP stripe) |
| `gqa_prefill` | num_tokens, context_len | as gqa_decode | CHUNK 128..8192 x GQA_CONTEXT | chunk attention core (causal; window or stripe) |
| `moe_partial` | num_tokens (world rows, unpadded) | hidden, experts, top_k, local_experts, intermediate, shared_intermediate (0 = all-to-all mode), dtype, weight_dtype fp8_e4m3 | FFN_ROWS 8..65536 | busiest core: router on own rows + local routed experts + shared-expert shard |
| `dense_ffn_partial` | num_tokens | hidden, intermediate (shard), dtype, weight_dtype bf16 | FFN_ROWS | relu2 MLP shard (dense layer 0, shared expert under all-to-all) |
| `lm_head`, `embed` | num_tokens | hidden, vocab shard, hc_mult 1, dtype | HEAD_ROWS / TOKENS | |
| `all_gather`, `reduce_scatter` | message_size_bytes | num_gpus, fabric | COMM_BYTES | neuron_cc |

## Row sources (`tools/neuron-bench-import/ergo_rows.py`)

| kind | source tag | basis |
|---|---|---|
| gqa_decode, gqa_prefill | `fit:attn-j10-j15` | ergo-trn2 docs/perf/attention.md fits (global decode 0.03 + 1.39 B ctx/1e6 ms; prefill 0.09 + k1 T P/1e9 + k2 T^2/2e9; local decode c0 + 0.0021 B; local prefill per 1k tokens) |
| gqa_proj | `fit:attn-j10` | prefill qkv 0.24 + o_proj 0.12 + kv_write 0.022 ms per 1k rows (tq 8, scaled by heads), decode block constant minus the CP-partial constant |
| moe_partial | `fit:moe-j14-j17+est:router` | t_call 16 us + per work item 143 us (<= 32 rows) / 158 us (128-row tile), busiest of 64 cores by uniform-routing Monte Carlo; shared shard j17 (48 us at T <= 32); router roofline |
| dense_ffn_partial | `fit:moe-j17(T<=32)` / `est:roofline` | j17 BF16 shard calls at small T, else 145 TF/s GEMM / 650 GB/s DMA |
| lm_head, embed | `est:roofline` | 145 TF/s, 650 GB/s |
| all_gather / reduce_scatter 2-32 ranks | `imported:trn2-flashnext` | measured (Qwen campaign runtime) |
| all_gather / reduce_scatter 64 (c4), 16 (c1) | `derived:ergo-scale` | scaled from 32 / 8 ranks (AG: latency x 1.25 + bandwidth x (n-1)/(m-1); RS x 1.25) |
| all-to-all | (arch) | all_gather of the same per-rank bytes x `a2a_factor` 1.5 (estimate) |

Measured Ergo rows: `ergo_rows.py --bench rows.jsonl` (format in ergo-trn2 docs/INTERFACES.md "Simulator presets").
