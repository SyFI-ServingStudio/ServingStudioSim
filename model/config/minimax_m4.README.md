# MiniMax-M4 configs

`minimax_m4.json` and `minimax_m4_dspark.json` follow the served configuration MiniMax released with
its M4 inference kernels: github.com/MiniMax-AI/MSA, branch `nv_dev`, commit 8d4b5a10,
`inference/high_tps/msa_v2/E2E_DEFINITIONS.md` (cited below as **E2E**; §1.1 target, §1.2 dense FFN,
§1.3 DSpark draft, §1.4 NVFP4 routed experts). Fields E2E does not state come from the MiniMax-M4 tech
report (§2.1 MSA2, §2.4 MoE/QAT/DSpark/RoPE, §4.2 config) or are ASSUMED below. No HF `config.json`
was released; field names are ours. Arch: `simulator/src/arch/minimax_m4_ep_moe_dspark.rs`.

## Target (`minimax_m4.json`), stated by E2E §1.1
hidden 7168; 68 layers, every layer sparse attention, layers 0-3 dense FFN, 4-67 MoE; 128 q heads, 1 KV
head, head_dim 256, V = K[64:256] (192, only K cached, FP8 E4M3); RoPE on dims [0, 64), theta 500000,
yarn factor 48 / original 24576 / beta_fast 32 / beta_slow 1 / mscale 1; Gemma RMSNorm eps 1e-6; per-head
Q/K norm; indexer 16 heads x 128, 16-token blocks, top-128 blocks, forced window = first block + the last 9
visible blocks (`sparse_local_blocks` 9), index keys softmax-pooled 4 centroids per block (ratio 4),
lookahead 2; MoE 384 routed experts top-4 + 1 shared expert, intermediate 5120, sigmoid + bias router,
route weights x 2.0; SwiGLU-OAI (`g sigmoid(1.702 g)(u + 1)`, gate <= 7, up in [-7, 7]) in experts and
dense FFN; dense FFN intermediate 20480 (E2E §1.1/§1.2); vocab 200064, untied BF16 embedding / lm_head.

Precision (E2E §1.1 "Weight format", §1.4): MXFP8 (E4M3 + UE8M0 per 32) for Q/K/O and index Q/K
projections, shared expert and dense FFN; routed experts NVFP4 W4A4 (E2M1 + E4M3 scale per 16 + per expert
one FP32 global scale for gate/up and one for down; activations quantised to NVFP4 inside the kernel);
index cache NVFP4 (E2M1 + E4M3 per 16 = 72 B per centroid row; `idx_cache` + `idx_cache_scales`).

## DSpark draft (`minimax_m4_dspark.json`), stated by E2E §1.3
5 dense layers; 128 q heads, 1 KV head, head_dim 256, value 256; sliding window 2048; non-causal within
the block; FFN 20480 SwiGLU-OAI; draft block = 7 query rows (anchor + 6 mask tokens, mask id 200058)
-> 7 draft tokens, verify width 8 (`block_size` 7, arch default `draft_tokens` 7; `draft_tokens` 1..7
drafts that many rows, as vLLM's DSpark sizes the block by `num_speculative_tokens`); features = target
residual after layers 4, 19, 35, 51, 67 (35840 values -> BF16 `fc`); vanilla Markov head rank 256; draft
KV BF16, 5 x 1024 B per position, replicated on every rank; weights MXFP8 for q/k/v/o and gate/up/down,
BF16 for `fc`, norms and Markov head. Acceptance: the M4 traces carry a per-position acceptance
p = 0.825871, so k = 7 accepts (1 - p^8) / (1 - p) = 4.50 tokens per verify step (user decision).

## How the arch prices the released precision
| part | priced as | source |
|---|---|---|
| MXFP8 projections (attention + index Q/K, dense FFN, shared expert) | DeepGEMM MXFP8 GEMM (`deepgemm_mxfp8`, E4M3 + UE8M0 per 32), the GEMM alone; per-32 scales counted in weight bytes | `quantization_config`; the activation cast is fused into the producing norm |
| routed experts | NVFP4 W4A4 MegaMoE (best of the registered NVFP4 backends per shape) | `quantization_config.routed_experts`; weight bytes 9/16 B per element + 2 FP32 global scales |
| shared expert | per MoE call the faster of: inside the NVFP4 MegaMoE launch (`deepgemm_sm100_upstream_nvfp4_gs`, MXFP8 shared) or a routed-only launch plus its own MXFP8 GEMMs | both sides priced every call; the loser's leaves stay at 0 ms |
| attention prologue | one launch writes the q/k norm + RoPE, the FP8 KV vector and the pooled NVFP4 index keys (`qk_norm_rope_fp8_kv_write_pooled_index`); the indexer prices no key compression or store | |
| draft GEMMs | q/k/v/o and gate/up/down on `deepgemm_mxfp8`, 1 + 1/32 B per weight; `fc`, lm_head and the Markov head BF16 | the draft's `quantization_config.layers` |

## ASSUMED or not modeled
| field | value | why |
|---|---|---|
| `max_position_embeddings` | 1048576 | report: 1M-token context (E2E only sizes caches by `max_context`) |
| index compressor pending state | not in the KV layout | E2E keeps a BF16 ring of 32 raw index keys per layer (`idx_tail`, 544 KiB/request over 68 layers); recomputed on a prefix hit |
| router scoring | priced as DeepGEMM's mega gate with `sqrtsoftplus` | the kernel only takes `sqrtsoftplus`; same GEMM, top-k and slot map (proxy) |
| SwiGLU-OAI | priced as the SiLU-and-mul kernel | same elementwise traffic (2 x I BF16 in, I out); the clamps, `sigmoid(1.702 g)` and `+ 1` add a few FLOPs per element of a memory-bound launch; `hidden_act` is not read |
| `rope_theta`, `rope_scaling`, `routed_scaling_factor`, `sparse_local_blocks` | as released | no timing effect (top-128 fixed) |
