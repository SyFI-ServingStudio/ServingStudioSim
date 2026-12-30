# Qwen3.8-27B-NVFP4 on Hopper (H100, H200), vLLM TP1

What Hopper changes against the B200 model in [`../qwen38-27b/README.md`](../qwen38-27b/README.md), and the
evidence for it. The captures were taken on 2026-11-03 for PR #111 (author IKACE).

**Status.**

| | H100 | H200 |
|---|---|---|
| Rows | complete; one comes from another machine (below) | complete |
| Kernel time per step against the captures | 1.6% low | 1.4% low |
| Attention projection on batches off the grid | fails for decode-only steps, twice | passes, twice |
| Output tokens per second against the captures | 1.8% to 4.8% high | 1.7% to 4.9% high |
| Public presets | arch and sim preset, against the plan (last section) | arch and sim preset |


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
(`hopper/tile_scheduler.hpp:610`). `SHARED_WORK_WEIGHT` (0.1) is unchanged. It was fitted to PR #111's 1,722 decode-only rows,
not to the rows here, and only decides where on the grid a batch is read. It does not multiply a kernel time.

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

**Larger step budgets.** The captured servers, the packs and the public presets all use a budget of 2,048 tokens, the size of
the largest graph. A larger `max_batch_tokens` is allowed. It can produce the steps described under "Many prompts in one step
past the graph", and for those no single-step accuracy holds.

## Rows

2,465 H100 rows (H100 80GB HBM3) and 2,354 H200 rows, measured on 2026-12-30 at `9790a709f` in the images
`vllm:06bfcd935548ec9e` and `default:1d164b041d4e8891`. One row per GPU, `gdn_prefill_post_conv` at 262,144 tokens, was
added at `ea4a06a9e` in the same vLLM image. On the H200 three older rows measured beside it came out within 0.13%. None of PR #111's rows is included: they came from an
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

**The H100 row at 262,144 tokens comes from another machine,** with driver 620.70.06 where the other 2,464 H100 rows have 620.70.10.
It reads 5.607 ms. Three older rows measured beside it came out at -0.36% (2,048 tokens), -2.17% (65,536) and -2.70% (131,072), so
expect it to sit up to about 3% below what the first machine would read. The value is not adjusted and the older rows are kept. Twice
the tokens take 2.00 times as long on that machine and 2.01 times on the H200. Between the two H100 rows as shipped the ratio is 1.95,
because they come from two machines.

## Attention on batches the grid does not hold

102 batches per GPU, measured apart from the grid. The rule was written before the measurement: a main group passes with a median
error within 5% and every batch within 10%. The groups come in two sets of 40 batches. Set d showed that the split count was
modelled wrong and the model was changed, so its verdict is not independent. Set r stayed unread until the model was final and
main was merged. It was then read once, and nothing was changed after it.

**Main groups: the H200 passes and the H100 fails, on both sets.** Error of the projection against the measured batch, median (worst):

| Group | Batches per set | H100, set d | H100, set r | H200, set d | H200, set r |
|---|---:|---:|---:|---:|---:|
| `c32_decode` | 6 | **+7.1% (+12.4%)** | **+11.1% (+11.9%)** | +3.9% (+8.1%) | +4.7% (+7.8%) |
| `c64_decode` | 6 | **+9.7% (+11.5%)** | **+10.4% (+12.6%)** | +2.6% (+3.6%) | +2.6% (+3.2%) |
| `c32_mixed` | 4 | +1.3% (+4.4%) | +1.9% (+8.3%) | +3.4% (+4.5%) | +4.5% (+8.8%) |
| `c64_mixed` | 4 | -0.7% (+3.5%) | -2.3% (-6.0%) | -1.3% (-2.8%) | -1.6% (-4.6%) |
| `c32_past` | 4 | +0.5% (-7.1%) | -0.4% (-1.7%) | +2.4% (-5.3%) | +1.8% (+2.8%) |
| `prefill_mixed` | 4 | +1.6% (+6.4%) | -0.4% (+0.8%) | +1.6% (+6.0%) | +0.4% (+1.3%) |
| `prefill_past` | 4 | +0.1% (-1.0%) | -1.1% (-2.6%) | +0.5% (+1.0%) | +0.8% (+2.3%) |
| `boundary` | 4 | +0.2% (+0.7%) | -0.9% (-2.5%) | -0.2% (-0.6%) | -1.1% (-2.4%) |
| `chunk` | 4 | -1.6% (-3.1%) | +0.0% (+4.6%) | -1.8% (-2.9%) | +0.6% (+5.0%) |

A set has four or six batches per group. If they were random draws, the range from the lowest to the highest error would hold the
group's true median with 88% probability for four and 97% for six. For set r's failing groups that range is +2.8% to +11.9%
(`c32_decode`) and +7.0% to +12.6% (`c64_decode`) on the H100. Two passing H200 groups have a range that crosses 5%:
`c32_decode` (+2.6% to +7.8%) and `c32_mixed` (+3.4% to +8.8%).

Absolute error of the 40 batches, p50 / p90 / worst: H100 2.6 / 10.7 / 12.4% (d) and 1.9 / 11.1 / 12.6% (r), H200
2.7 / 5.1 / 8.1% (d) and 2.3 / 5.0 / 8.8% (r). A second measurement of set d's batches agreed within 4%.

**Many prompts in one step past the graph (`many_past`, six batches): outside the limits on both GPUs.** Median +0.8% (H100) and
+2.0% (H200), worst +47% and +49%, one batch (above). The four steps recorded in B200 captures, `many_recorded`, are within
2.3% and 3.5%.

**A limit of the projection: unequal lengths are priced as equal ones.** A batch is read from the rows at one equivalent length, as
if all its requests had it. The last batch of `c64_decode` in set r has 64 decodes with a mean length of 2,025 tokens and is read at
2,515:

| | Predicted | Measured | Error |
|---|---:|---:|---:|
| H100 | 230.1 us | 204.4 us | +12.6% |
| H200 | 205.5 us | 199.0 us | +3.2% |

All its requests get one split, and 64 decodes is a grid point, so neither the split count nor the decode axis explains the miss.
Over the group's six batches the H100 is predicted 11.6% slower than the H200 and measured 3.6% slower (medians). Rows of equal
length are that much slower on the H100, and the real unequal batches are not: that is where the error enters. Reading the
batches at their plain mean length is no fix: the H100 then reads 15.6% low and the H200 21.1% (medians; an independent
recomputation gave 14.8% for the H100, and the difference was not traced). Why the hardware behaves so is not known.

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

**Operations that read low.** Share of the measured kernel time of the decode steps and of the mixed steps, and signed error:

| Operation | H100, decode | H100, mixed | H200, decode | H200, mixed |
|---|---:|---:|---:|---:|
| `gdn.qkvz` (FP8) | 8.5%, -2.3% | 5.1%, -10.2% | 7.4%, -4.0% | 4.7%, -7.7% |
| `gdn.out_proj` (FP8) | 4.3%, -17.3% | 2.1%, -12.8% | 3.7%, -14.6% | 2.1%, -18.2% |
| `gqa.qkv_proj` (FP8) | 2.6%, -2.2% | 1.5%, -7.6% | 2.3%, -2.6% | 1.4%, -4.5% |
| `gqa.o_proj` (FP8) | 1.3%, -12.0% | 0.7%, -13.0% | 1.2%, -8.5% | 0.7%, -18.5% |
| `input_norm` | 1.5%, -18.5% | 0.9%, -8.4% | 1.7%, -20.5% | 0.9%, -11.3% |
| `ffn.post_attention_norm` | 1.1%, -25.8% | 0.5%, -9.0% | 1.2%, -24.9% | 0.4%, -11.4% |
| `gdn.decode.recurrent` | 22.5%, -1.3% | | 19.1%, -3.8% | |
| `gdn.ba` (BF16) | 1.7%, -10.8% | 0.3%, -11.9% | 2.0%, -15.1% | 0.3%, -18.0% |
| `gdn.prefill.chunk_delta_rule` | | 2.5%, -6.2% | | 2.5%, -7.6% |

Share times error gives what each leaves in a decode step: the four FP8 projections 1.2% (H100) and 1.0% (H200), the two norms
0.6% on both, the recurrence 0.3% and 0.7%.

## Are the rows and the captures the same kernels?

The rows ran on vLLM v0.36.0 (`770a0d5e`, image `vllm:06bfcd935548ec9e`: torch 2.14.0, Triton 3.8.0, FlashInfer 0.7.6.post1). The
captures ran the fork's `e1423a4d`. Its requirements pin torch 2.13.0 and FlashInfer 0.7.0, but the captures do not record what was
installed. The table compares the two sources. All kinds use the vLLM image but for the last line.

| Kind / backend | Function the row times | Same implementation in `e1423a4d`? |
|---|---|---|
| `single_gemm` / `vllm_cutlass_fp8_tensor` (FP8 projections) | `cutlass_scaled_mm` | Yes: same SM90 kernel and CUTLASS revision (v4.7.1); only includes and an operand check moved. The compiler may differ |
| `multi_add_rms_norm` / `vllm_inductor` (both norms) | native `rms_norm`, `fused_add_rms_norm` | Same Python. torch generates the kernel at run time, and its version differs |
| `static_fp8_quant`, `silu_and_mul` / `vllm_inductor` | `QuantFP8`, `SiluAndMul` | As above |
| `gdn_recurrent_decode` / `vllm_triton` | `fused_recurrent_gated_delta_rule_packed_decode` | **No.** With FP32 state on SM90, v0.36.0 tiles the value dimension by 4 and `e1423a4d` by 32. The captured launches have 4 tiles for 128 values, so they ran the latter |
| `gdn_recurrent_decode` / `vllm_triton_sigmoid_gating` | `fused_sigmoid_gating_delta_rule_update` | Yes. v0.36.0 adds a scale constant, 1.0 |
| `gdn_chunk_delta_rule` / `flashinfer` | FlashInfer's SM90 delta rule | **No.** `delta_rule_sm90.py` differs in 474 lines between 0.7.0 and 0.7.6.post1, `delta_rule_cp_sm90.py` in 12 |
| `gdn_prefill_post_conv` / `vllm_triton` | `fused_post_conv_prep` | Same work. Row offsets are int64 in v0.36.0, int32 in `e1423a4d` |
| `gdn_gated_rms_norm`, `qk_rms_norm_rope_gate` / `vllm_triton` | `rmsnorm_fn`, the fused q/k norm | Same work. The row index is int64 in v0.36.0 |
| `gdn_causal_conv_prefill`, `gdn_causal_conv_decode` / `vllm_triton` | `causal_conv1d_fn`, `causal_conv1d_update` | Same path. v0.36.0 drops a branch that is off, and a launch dependency in the decode kernel |
| `single_gemm` / `vllm_marlin_nvfp4` | `apply_fp4_marlin_linear` | Same path for BF16 activations |
| `fa3_varlen_attention` / `vllm_fa3` | `flash_attn_varlen_func` | Same `hopper/` files (flash-attention `cb32b88`, captures `9cd61de`) |
| `kv_cache_append` / `vllm_cuda_packed_kv` | `reshape_and_cache_flash` | Same copy. v0.36.0 adds a layout option that is off |
| `single_gemm` / `torch_linear_vllm` (`gdn.ba`) | torch's linear, through cuBLAS | Same call. The torch and cuBLAS versions differ |
| `elementwise`, `indexed_row_copy` | torch and Triton operations | Image `default:1d164b041d4e8891` (torch 2.10.0, CUDA 12.8), not vLLM's torch |

- **FP8 projections:** the sources give no reason for the low reading.
- **The two norms and `gdn.ba`:** another torch version is a candidate cause, not a shown one.
- **`gdn.decode.recurrent` and `gdn.prefill.chunk_delta_rule`:** the captured kernel is another one. vLLM's source calls the tile of 4
  the fastest at every shape it measured, which has the sign of the error. How much of the error this explains is not measured.

**The int32 offset of `gdn_prefill_post_conv`.** PR #111 masked the grid cells past 2^31 because its engine faulted at 262,144 tokens
on an H100. The offset is int32 only in `e1423a4d`. v0.36.0 computes it in int64, and B200 and H200 have measured rows at that shape,
so no cell is masked.

## End to end against the captures

The four captured workloads, simulated with these rows at multiplier 1.0 and the KV pool each server logged (36.80 GiB for case 03
on the H100 and 36.89 GiB for the others, with at most 256 sequences; 95.54 GiB on the H200). All eight cases can be compared: every
request finishes on both sides with the same output length, the requests arrive as in the capture, the prefix cache hit rate is 0%,
and nothing is preempted. TTFT and TPOT are the engine's own, without the HTTP front end. Each cell is the measured value
and the simulation's error:

| Case | Output tok/s | TTFT p50, ms | TTFT p90, ms | TTFT p99, ms | TPOT p50, ms | TPOT p90, ms | TPOT p99, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| **H100** 03, c32 | 524.1, +4.0% | 557, +0.3% | 4,499, -3.3% | 7,799, -3.0% | 55.1, -1.9% | 59.8, -0.3% | 75.0, -1.5% |
| 04, c32 | 143.1, +1.8% | 1,269, -19.1% | 7,545, -2.4% | 12,695, -2.3% | 200.6, +1.2% | 205.4, +0.6% | 207.5, -0.3% |
| 05, c64 | 1,840.0, +4.8% | 230, +6.4% | 2,104, -1.4% | 2,488, +0.0% | 25.3, -4.0% | 35.7, -4.6% | 158.1, -6.8% |
| 11, c1 | 3.8, +2.5% | 6,570, -2.1% | 23,511, -2.2% | 25,557, -2.2% | 11.1, -3.1% | 12.8, -3.8% | 13.0, -3.0% |
| **H200** 03, c32 | 543.9, +4.0% | 462, +19.0% | 4,444, -3.7% | 7,692, -3.3% | 53.8, -3.1% | 59.3, -2.8% | 74.0, -3.0% |
| 04, c32 | 145.2, +2.4% | 1,254, -19.8% | 7,496, -3.6% | 12,548, -3.0% | 199.6, -0.3% | 204.6, -1.0% | 206.1, -1.6% |
| 05, c64 | 2,045.1, +4.9% | 217, +9.3% | 2,120, -4.2% | 2,504, -2.6% | 22.8, -5.4% | 34.3, -8.4% | 148.8, -3.7% |
| 11, c1 | 3.9, +1.7% | 6,490, -2.0% | 23,127, -1.2% | 25,134, -1.2% | 9.8, -1.0% | 11.3, -1.8% | 11.5, -1.9% |

- **Throughput is 2% to 5% high.** Two known parts have that sign: the kernels read 1% to 3% low, and at multiplier 1.0 the simulation
  has no time between kernels.
- **Three TTFT medians are about 20% off,** with p90 and p99 within 4%: case 04 on both GPUs and case 03 on the H200 (below).
- **At the client,** the measured TTFT p50 is 12 to 227 ms later than at the engine. The simulation has no such time.

**The three TTFT medians, request by request.** The first 32 requests arrive together, the other 96 one by one as others finish:

| TTFT p50, measured to simulated | All 128 | First 32 | Other 96 | Simulated minus measured per request, median / mean |
|---|---:|---:|---:|---:|
| H100 04 | 1,269 to 1,027 ms, -243 ms (-19.1%) | -190 ms (-2.9%) | -218 ms (-17.6%) | -212 / -146 ms |
| H200 04 | 1,254 to 1,006 ms, -248 ms (-19.8%) | +342 ms (+5.7%) | -117 ms (-10.5%) | -37 / -115 ms |
| H200 03 | 462 to 549 ms, +88 ms (+19.0%) | -154 ms (-3.8%) | +5 ms (+1.3%) | -22 / -28 ms |

- **Case 03 on the H200 is where the median falls, not a slower simulation.** Request by request the simulation is 22 ms early. Few
  requests have a TTFT near the median: the two middle ones are at 460 and 463 ms measured, and at 516 and 582 ms simulated.
- **Case 04 is a real difference, and not one of the first arrivals:** the other 96 requests alone are 141 ms (H100) and 126 ms (H200)
  early on average, in steps of about 200 ms. Both sides cut the prompts into chunks of the same sizes. The engine takes 173 and 181 ms
  longer from scheduling a request to its first token, about one step, and queues it 32 and 55 ms less. An engine that schedules a
  step while the one before still runs would look like this. The captures do not record that setting, so the cause is not shown.

**Measured GPU cycle over the critical path of the measured kernels**, the multiplier the Analyzer recommends per case (03, 04, 05,
11): H100 1.0187, 1.0168, 1.0334, 1.0154; H200 1.0199, 1.0148, 1.0339, 1.0203. No preset uses them.

## What is open

- **H100 decode-only attention** reads 7% to 11% high (median). The plan written before the measurement keeps attention rows that fail
  set r out of the public presets. Set r failed on the H100, and the H100 is offered all the same. That was decided later, because
  the effect on a whole step is at most about 1.2% in the captures.
- **FP8 projections and the two norms** read low, not explained (above).
- **Steps past 2,048 tokens with many short prompts** have no single-step accuracy (above).
- **Alignment.** [`qwen38_27b_nvfp4_h100_tp1`](../../../presets/alignment/qwen38_27b_nvfp4_h100_tp1/campaign.yaml) and
  [`qwen38_27b_nvfp4_h200_tp1`](../../../presets/alignment/qwen38_27b_nvfp4_h200_tp1/campaign.yaml) hold `diverse_100`
  and the four cases. They have not been captured, and their Inductor kernel names come from the fork above.
