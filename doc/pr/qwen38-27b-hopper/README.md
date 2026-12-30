# Qwen3.8-27B-NVFP4 on Hopper (H100, H200), vLLM TP1

What Hopper changes against the B200 model in [`../qwen38-27b/README.md`](../qwen38-27b/README.md), and the
evidence for it. The captures were taken on 2026-11-03 for PR #111 (author IKACE).

**Status: the program runs, its kernel rows are not measured yet.** A simulation on H100 or H200 stops with missing
rows until a fill supplies them, and there is no public preset.

## Captures

vLLM fork `e1423a4d`, one GPU, FP8 KV, FP32 GDN state, prefix caching, `--max-model-len 131072`, chunk 2048. Cases
03 (balanced, c32), 04 (prefill spectrum, c32), 05 (decode spectrum, c64) and 11 (long-prefill ladder, c1) of the
B200 pack. There is no `diverse_100` capture.

| | H100 80GB HBM3 | H200 |
|---|---|---|
| `gpu_memory_utilization` | 0.75 | 0.85 |
| `max_num_seqs` | 256 (the default 1,024 runs out of memory at start-up) | vLLM default |
| `Available KV cache memory` | 36.89 GiB | 95.54 GiB |

Share of measured forward kernel time over the four cases:

| Operation | Kernels | H100 | H200 |
|---|---|---:|---:|
| `mlp.gate_up` + `mlp.down` | Marlin, 1-3 launches per GEMM by m | 64.7% | 66.5% |
| `gqa.attention` | `FlashAttnFwdSm90` + `FlashAttnFwdCombine` | 9.2% | 9.4% |
| the four FP8 projections | `cutlass_3x_gemm_sm90_fp8` | 10.9% | 9.9% |
| `gdn.decode.recurrent` | Triton packed decode | 4.4% | 3.5% |
| `gdn.prefill.chunk_delta_rule` | FlashInfer SM90, context-parallel set or fully fused by shape | 2.0% | 2.0% |

## What the program does differently on SM90

The GPU's compute capability in `gpu/spec.json` picks the program. Only 9.0 and 10.x build; any other GPU is refused.

| | SM100 | SM90 |
|---|---|---|
| NVFP4 linears (MLP, lm_head) | `flashinfer_cutedsl` after an NVFP4 activation quant | `vllm_marlin_nvfp4` (Marlin W4A16) on the BF16 activation; the three quant launches do not exist |
| FP8 linears | `flashinfer_fp8_tensor` | `vllm_cutlass_fp8_tensor` |
| Attention | `gqa.prefill_attention` + `gqa.decode_attention` (trtllm-gen) | one `gqa.attention`: `fa3_varlen_attention` over the step's decode and prefill rows |
| GDN, norms, copies, KV append | Triton / FlashInfer / Inductor | same kinds and backends |

**Why attention is one kind.** In all eight captures each GQA layer runs KV append, then one FA3 main kernel, then its
combine, whatever the step holds. PR #111 priced the call as separate prefill and decode rows keyed by batch, longest
context and mean fill, over batches of one long request and equal short ones. Decode-only steps then read 22.4%
(H100) and 25.1% (H200) low at c64, 6.1% and 8.8% low at c32, and within 1.4% at c1. That key cannot tell a batch
with one long request from one with eight. `fa3_varlen_attention` instead projects the step's own (query, context)
list onto FA3's work: one CTA per KV head, 128-token query tile and split, dispatched in batch order over 132 SMs.
The projection's constants were fitted to PR #111's rows; mixed-length batches have not been measured.

**FlashAttention version.** vLLM v0.36 picks FlashAttention 4 for an FP8 cache with 256-wide heads on SM90 unless
`flash_attn_version` is set. The captured fork ran version 3, which is what the program prices, so both alignment
packs set it.

**int32 row offset.** vLLM's GDN post-conv kernel indexes rows as `token * stride + column` in int32 and faulted with
an illegal address at 262,144 tokens on H100. `gdn_prefill_post_conv` masks grid cells past 2^31 on every GPU.

## What is open

- **Rows.** All of PR #111's rows came from an uncommitted tree, an engine other than the pinned profiler image, and
  the timer before the full-clock wait, so none was carried over.
- **FP8 projections** read 6-18% low against the captures with PR #111's rows. Not explained.
- **Alignment.** [`qwen38_27b_nvfp4_h100_tp1`](../../../presets/alignment/qwen38_27b_nvfp4_h100_tp1/campaign.yaml) and
  [`qwen38_27b_nvfp4_h200_tp1`](../../../presets/alignment/qwen38_27b_nvfp4_h200_tp1/campaign.yaml) hold `diverse_100`
  and the four cases. They have not been captured, and their Inductor kernel names come from the fork above.
