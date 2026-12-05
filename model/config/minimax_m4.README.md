# MiniMax-M4 configs (speculative)

No checkpoint and no framework implementation exist (2026-12-04). `minimax_m4.json` and
`minimax_m4_dspark.json` are built from the MiniMax-M4 tech report (§2.1 MSA2, §2.4 MoE/QAT/DSpark/RoPE,
§3.1 kernels, §3.3 serving, §4.2 config). Arch: `simulator/src/arch/minimax_m4_ep_moe_dspark.rs`
(`minimax_m4_tp_attn_ep_moe_dspark`, `minimax_m4_dp_attn_ep_moe_dspark`).

## Stated by the report
hidden 7168; 68 layers (0-3 dense FFN, 4-67 MoE); MSA2 in every layer: MQA, 128 q heads, one shared
256-d cached vector per token (RoPE on 64 dims, V = the 192 nope dims), per-head QK RMSNorm, FP8 E4M3 KV
without block scales; o_proj 128 x 192 -> 7168; selection block 16, top-128 blocks; indexer 16 heads + 1 key
head, d 128 (RoPE 64), keys compressed 4:1, block score = max over heads and the block's 4 keys, lookahead 2;
384 routed experts, top-4, sigmoid scores + bias, 1 shared expert, expert intermediate 5120, SwiGLU;
block-scaled FP4 experts; DSpark 5 dense layers; 2.74T total / 66B active; 1M-token context.

## ASSUMED (not stated)
| field | value | why |
|---|---|---|
| `intermediate_size` (dense FFN) | 18432 | fits active 66B without embeddings (unit test `config_reproduces_the_reports_parameter_counts`) |
| `vocab_size` | 200064 | MiniMax M2/M3 |
| `routed_scaling_factor` | 2.0 | M3 (no timing effect) |
| `rope_theta` | 5e6 | M3 (no timing effect) |
| `sparse_local_blocks` | 1 | report: first + local blocks forced in; count not given (no timing effect: top-128 fixed) |
| expert weight format | MXFP4 | MegaMoE's native format (as Ergo / DeepSeek-V4.1) |
| index cache entry | 128 FP4 + UE8M0 per 32 = 68 B / compressed key | report: FP4 block-scaled, layout not given |
| index compressor pending state | not in the KV layout | <= 3 keys/layer/request (~100 KB); recomputed on a prefix hit |
| DSpark structure | Ergo-dspark scaled to hidden 7168: GQA 56 q / 8 kv x 128, FFN 14336, SWA 32768 BF16, block 8, markov rank 256, target layers [1,17,33,49,65] | report gives only "5 dense layers" |
| attention projections, indexer projections, dense FFN, shared expert | FP8 E4M3 | report: attention + shared expert FP8 |
