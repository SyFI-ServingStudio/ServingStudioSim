# Qwen3.8-27B-NVFP4 on Hopper (H100, H200), vLLM TP1

What Hopper changes against the B200 model in [`../qwen38-27b/README.md`](../qwen38-27b/README.md), and the
evidence for it. The captures were taken on 2026-11-03 for PR #111 (author IKACE).

**Status.** The rows are measured on both GPUs and no preset row is missing. Against the captures, kernel time per step is
1.6% low on the H100 and 1.4% low on the H200, summed over the four cases. The attention projection passes its check on
the H200 and fails it on the H100 for decode-only steps (+7% and +10% median). There is no public preset.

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

**The projection counts whole tiles, as the device does.** A request's splits are its 128-token KV tiles over one SM's share, both
rounded up (flash-attention `9cd61de`, `hopper/flash_prepare_scheduler.cu:159` and `:161`); each split holds
`ceil(tiles / splits)` of them (`:163`), and the SMs take a chunk's query tiles from the last to the first
(`hopper/tile_scheduler.hpp:610`). `SHARED_WORK_WEIGHT` (0.1), fitted to PR #111's rows, is unchanged.

**Many prompts in one step past the graph.** Past 2,048 tokens the grid holds at most two prompts, and a step with more is
priced as one chunk of equal work. One measured step of this kind, 57 short decodes beside four 128-token prompts, a
31-token chunk and prompts of 512 and 1,024 tokens, reads 47% (H100) and 49% (H200) high, about 50 us per attention
layer. How often such steps occur:

- In both Hopper packs (`diverse_100` and cases 03, 04, 05, 11) and in the B200 public preset: never. The chunk budget and the
  largest graph are both 2,048 tokens, so no step passes the graph. The B200 workload captures of the same five cases agree: 0 of
  21,287 steps. Up to 2,048 tokens, 16 of those steps held more than two prompts (`diverse_100` 1, case 04 4, case 05 11).
- With a larger chunk budget they do occur. In the B200 captures at 4,096 and 8,192 tokens (cases 16 to 20), 0.2% to 14% of the
  steps passed the graph with more than two prompts, at most seven, and in none were all prompts 256 tokens or shorter. Four of
  these recorded steps are among the measured batches (`many_recorded` below).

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

## Rows

2,464 H100 rows (H100 80GB HBM3, driver 620.70.10) and 2,353 H200 rows, all measured on 2026-12-30 at `9790a709f` in the
images `vllm:06bfcd935548ec9e` and `default:1d164b041d4e8891`. None of PR #111's rows is included: they came from an
uncommitted tree, another engine build, and the timer before the full-clock wait. New time over PR #111's for the same key,
median:

| Kind / backend | H100 | H200 |
|---|---:|---:|
| `single_gemm` / `vllm_marlin_nvfp4` | +0.6% | +0.4% |
| `single_gemm` / `vllm_cutlass_fp8_tensor` | +1.1% | +1.1% |
| `multi_add_rms_norm` / `vllm_inductor` | -3.7% | -6.7% |
| `static_fp8_quant` / `vllm_inductor` | -4.3% | -13.8% |
| `gdn_recurrent_decode` / `vllm_triton` (9 rows) | -5.7% | -14.7% |
| the other kinds | within 3.2% | within 4.2% |

The packed KV append costs more than `vllm_cuda` at the same shape: 2.5% to 7% on the H100 and 4% to 15% on the H200 from 32
tokens on, and 19% and 37% for one token (0.6 and 1.2 us).

## Attention on batches the grid does not hold

102 batches per GPU, measured apart from the grid. A main group passes with a median error within 5% and every batch within
10%. A second set of the same groups stays unread, to judge a later change of the model.

**Main groups: the H200 passes, the H100 fails.** Error of the projection against the measured batch, median (worst):

| Group | H100 | H200 |
|---|---:|---:|
| `c32_decode` | **+7.1% (+12.4%)** | +3.9% (+8.1%) |
| `c64_decode` | **+9.7% (+11.5%)** | +2.6% (+3.6%) |
| `c32_mixed`, `c64_mixed` | +1.3% (+4.4%), -0.7% (+3.5%) | +3.4% (+4.5%), -1.3% (-2.8%) |
| `c32_past` | +0.5% (-7.1%) | +2.4% (-5.3%) |
| `prefill_mixed`, `prefill_past` | +1.6% (+6.4%), +0.1% (-1.0%) | +1.6% (+6.0%), +0.5% (+1.0%) |
| `boundary`, `chunk` | +0.2% (+0.7%), -1.6% (-3.1%) | -0.2% (-0.6%), -1.8% (-2.9%) |
| absolute error of all 40 batches, p50 / p90 / worst | 2.6 / 10.7 / 12.4% | 2.7 / 5.1 / 8.1% |

These batches showed the fractional split count, so the H200's pass is not an independent one.

**Many prompts in one step past the graph (`many_past`, six batches): outside the limits on both GPUs.** Median +0.8% (H100) and
+2.0% (H200), worst +47% and +49%, one batch (above). The four steps recorded in B200 captures, `many_recorded`, are within
2.3% and 3.5%.

**Why the H100's decode-only steps read high is not known.** The rows they are read from hold requests of equal length. Past
1.45 TB/s of KV read, those rows take 14% longer on the H100 than on the H200 (median), and batches of mixed lengths about
5% longer. Neither the share of SMs the model leaves idle nor the read rate orders the error of the mixed batches (rank
correlation 0.03 and -0.02). A repeat of the batches agreed within 4%.

## Kernel time against the captures

PR #111's captures of cases 03, 04, 05 and 11, analyzed with these rows at multiplier 1.0. Every run loaded vLLM
`0.1.dev21921+ge1423a4d7`, FlashAttention 3 and 1,568-token pages. 99.1% to 99.9% of the kernel time is mapped. Signed / absolute
error over the four cases, with the absolute error per step at p50, p90 and p99:

| Steps | H100 | p50 / p90 / p99 | H200 | p50 / p90 / p99 |
|---|---:|---:|---:|---:|
| prefill | -1.1 / 1.2% | 0.9 / 2.8 / 5.7% | -1.1 / 1.5% | 0.6 / 4.2 / 10.4% |
| mixed | -1.6 / 1.9% | 1.9 / 4.6 / 13.4% | -1.1 / 1.8% | 1.4 / 4.2 / 13.6% |
| decode | -2.5 / 2.5% | 2.7 / 3.1 / 4.4% | -2.9 / 2.9% | 3.1 / 3.6 / 4.5% |
| all | -1.6 / 1.7% | | -1.4 / 1.9% | |

Largest operations of the decode steps, share of measured kernel time and signed error:

| Operation | H100 | H200 |
|---|---:|---:|
| `ffn.gate_up` (Marlin) | 24.2%, -1.5% | 26.3%, +0.4% |
| `gdn.decode.recurrent` | 22.5%, -1.3% | 19.1%, -3.8% |
| `ffn.down` (Marlin) | 16.4%, -0.6% | 17.8%, +0.5% |
| `gdn.qkvz` (FP8) | 8.5%, -2.3% | 7.4%, -4.0% |
| `gqa.attention` | 7.2%, +5.7% | 7.8%, +1.5% |
| `gdn.out_proj` (FP8) | 4.3%, -17.3% | 3.7%, -14.6% |

In the mixed and prefill steps the two MLP linears are 70% to 71%, at +2.5% and -1.2% (H100) and +3.3% and -2.5% (H200).

**What the attention error leaves in a decode step:**

| Case | H100: share, error, effect on the step | H200 |
|---|---:|---:|
| 03, 32 concurrent | 11.1%, +11.0%, +1.2% | 11.4%, +5.8%, +0.7% |
| 05, 64 concurrent | 6.2%, +6.8%, +0.4% | 6.7%, +1.4%, +0.1% |
| 11, one request | 8.8%, -2.2%, -0.2% | 9.1%, -2.7%, -0.2% |

Each attention call is two captured kernels, `FlashAttnFwdSm90` and `FlashAttnFwdCombine`, one pair per layer and step.
Their durations overlap by 1.2% (H100) and 1.3% (H200) of their sum, and the row times the pair as one call. The one to
three Marlin kernels of a linear do not overlap.

## What is open

- **H100 decode-only attention** reads 7% to 10% high, cause unknown (above).
- **FP8 projections** read 2% to 18% low against the captures (`gdn.out_proj` most), as they did with PR #111's rows. Not explained.
- **`input_norm` and `ffn.post_attention_norm`** read 18% to 28% low in decode steps, at 1% to 2% of the time each.
- **Alignment.** [`qwen38_27b_nvfp4_h100_tp1`](../../../presets/alignment/qwen38_27b_nvfp4_h100_tp1/campaign.yaml) and
  [`qwen38_27b_nvfp4_h200_tp1`](../../../presets/alignment/qwen38_27b_nvfp4_h200_tp1/campaign.yaml) hold `diverse_100`
  and the four cases. They have not been captured, and their Inductor kernel names come from the fork above.
