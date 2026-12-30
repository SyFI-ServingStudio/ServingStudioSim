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
| KV append | `vllm_cuda`: 16-token pages, K and V in separate halves of a page | `vllm_cuda_packed_kv`: the engine's 1,568-token page, K and V packed in the last dimension |
| GDN, norms, copies | Triton / FlashInfer / Inductor | same kinds and backends |

**Why attention is one kind.** In all eight captures each GQA layer runs KV append, then one FA3 main kernel, then its
combine, whatever the step holds. PR #111 priced the call as separate prefill and decode rows keyed by batch, longest
context and mean fill, over batches of one long request and equal short ones. Decode-only steps then read 22.4%
(H100) and 25.1% (H200) low at c64, 6.1% and 8.8% low at c32, and within 1.4% at c1. That key cannot tell a batch
with one long request from one with eight. `fa3_varlen_attention` instead projects the step's own (query, context)
list onto FA3's work: one CTA per KV head, 128-row query tile and split, dispatched in batch order over 132 SMs.

**The split count.** vLLM passes `num_splits=32` to a step whose decode and prefill tokens together are at most the largest
capture size (`num_actual_tokens` in `FlashAttentionMetadataBuilder.build`, the same in the fork and v0.36), and 0 past it,
where FA3 picks another kernel. Query, grid and rows follow that sum: 2,047 prefill tokens beside one decode run with 32,
2,048 with 0, and no step is interpolated between the two.

**One weight is still a starting value.** `SHARED_WORK_WEIGHT` (0.1) was fitted to PR #111's rows, which passed another split
count and held no batch of mixed lengths. Between 0 and 0.25 it moves a decode step by +4% to -5%. The new rows judge it
on engine-like batches the grid does not hold, per GPU: a median error within 5% in every group and 10% on every batch.
A second set of batches in the same groups stays sealed, to judge a refit.

**Many prompts in one step past the graph.** Past 2,048 tokens the grid holds at most two prompts, and a step with more is
priced as one chunk of equal work. On invented rows one such step, of many 128-token prompts, read 68% high (about 80 us per
attention layer), so the measured errors of these steps are reported beside the verdict. How often they occur:

- In both Hopper packs (`diverse_100` and cases 03, 04, 05, 11) and in the B200 public preset: never. The chunk budget and the
  largest graph are both 2,048 tokens, so no step passes the graph. The B200 workload captures of the same five cases agree: 0 of
  21,287 steps. Up to 2,048 tokens, 16 of those steps held more than two prompts (`diverse_100` 1, case 04 4, case 05 11).
- With a larger chunk budget they do occur. In the B200 captures at 4,096 and 8,192 tokens (cases 16 to 20), 0.2% to 14% of the
  steps passed the graph with more than two prompts, at most seven, and in none were all prompts 256 tokens or shorter. Four of
  these recorded steps are among the batches to measure.

**KV cache view.** The hybrid allocator grows a page to 1,568 tokens. FlashAttention accepts any multiple of 16, so on SM90 vLLM
views the page whole, for the KV append as well as for attention. K and V are the two halves of the last dimension, so a
head's rows are 512 elements apart and V starts 256 after K. vLLM's append kernel copies a row as one run only when the heads
are contiguous; on this view it goes head by head. The `vllm_cuda` rows hold K and V apart and time the other branch, so SM90
has its own backend, `vllm_cuda_packed_kv`, on the view the attention rows read.

**The B200 append rows differ from the engine in three ways**, and are not changed here. The append is 0.58% of the B200 kernel
time.

| | B200 engine | B200 rows (`vllm_cuda`) |
|---|---|---|
| Page of the view | 32 tokens (FlashInfer accepts 16, 32, 64 and larger powers of two; the capture ran the `P32` kernels) | 16 tokens |
| Layout | HND (the capture logged LBHNC) | NHD |
| K and V | packed in the last dimension | separate halves of a page |

Rows of equal width differ by 0-2% (median) between pages of 16, 32 and 64 tokens. The effect of the other two is not measured.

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
