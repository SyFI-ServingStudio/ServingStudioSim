# feat(qwen38): Qwen3.8-27B-NVFP4 on H100 and H200, vLLM TP1

Ports PR #111 (author IKACE) to main's present structure.

## Purpose

Model `nvidia/Qwen3.8-27B-NVFP4` as vLLM serves it on one H100 or one H200. Hopper has no FP4 tensor cores, so vLLM runs other
kernels there than on the B200.

**Kept from PR #111**

- The kernel path by GPU: Marlin W4A16 for the NVFP4 linears, CUTLASS SM90 for the FP8 ones, FlashAttention 3 over the FP8
  cache.
- The two GEMM runners, `single_gemm` / `vllm_marlin_nvfp4` and `vllm_cutlass_fp8_tensor`.
- The two alignment packs and their label rules, and the captures as evidence.

**Changed**

- Attention is one new kind, `fa3_varlen_attention` / `vllm_fa3`, over the step's prefill and decode requests together. It
  replaces PR #111's `vllm_fa3` backend of `paged_attn_batch_decode` and `paged_attn_batch_prefill`, whose key could not
  tell one long request from eight and read the attention of decode-only steps up to 25% low.
- The KV append is priced on the engine's packed 1,568-token page, by a new backend `kv_cache_append` / `vllm_cuda_packed_kv`.
- The GPU's compute capability in `gpu/spec.json` picks the path. PR #111 listed GPU names.

**Dropped**

- The int32 mask of `gdn_prefill_post_conv`. The offset is int32 only in the captures' engine, `e1423a4d`. The engine the rows are
  measured on (v0.36.0, `770a0d5e`) computes it in int64, and the B200 has a measured row at that shape.
- PR #111's profile rows. They came from an uncommitted tree and an engine other than the profiler image. All rows are new.
- Its campaign metrics and matrix, and the declared `gpu_time_multiplier` of each pack: they were derived from those rows.

**Changes that reach other models**

- `fa4_varlen_projection` is now `varlen_projection`, shared by the FA4, relative-bias and FA3 kinds. FA4 and relative-bias
  results do not move (arch goldens).
- `op::gemm_quantizing_input` is renamed `gemm_with_quantized_weight` (Kimi K3.1 calls it). Same kernels.
- A public preset may sweep its GPU (`public_api`, the listing hunks of `267468d69`).
- `qk_rms_norm_rope_gate`, `multi_add_rms_norm`, `static_fp8_quant` and `silu_and_mul` runners compare their correctness check in
  blocks, so that the largest shapes fit in 80 GB. The timed launches are the same.
- `gpu/spec.json` gives the H100 SXM5 and H200 L2 size, 50 MB.

**Presets.** Two alignment packs, `qwen38_27b_nvfp4_{h100,h200}_tp1`. The public arch and sim presets of Qwen3.8-27B-NVFP4 now
serve the B200, the H200 and the H100, and `gpu` is a required parameter: **a request written before must add `"gpu": "NVIDIA B200"`**.
B200 answers do not change. The H200 and the H100 have their servers' KV pools, the H100 also its limit of 256 sequences, and
multiplier 1.0, since none is calibrated.

**The H100 is offered against the plan.** The plan written before the measurement keeps attention rows out of the public presets
when set r fails. Set r failed on the H100, in two of nine groups: `c32_decode` +11.1% (worst +11.9%) and `c64_decode` +10.4% (worst
+12.6%). The H100 is offered all the same. That is a later decision, because the effect on a whole step is at most about 1.2% in the
captures. The plan, its limits and the verdict are unchanged: expect the attention of an H100 decode-only step to read about 10% to
11% high. The H100 presets are commit `c57f66b30`; the goldens that follow it cover the H100 too.

**Profile data.** 2,465 H100 and 2,354 H200 rows in 15 kinds, in commits of their own. No row of another GPU changes. #155 conflicts
with this branch only in the shared `profile_db` files, which `just merge-db` resolves.

One H100 row, `gdn_prefill_post_conv` at 262,144 tokens (5.607 ms), comes from another machine, with driver 620.70.06 where the other
H100 rows have 620.70.10; engine and image are the same. Three shipped rows measured again beside it read -0.36%, -2.17% and -2.70%
(2,048, 65,536 and 131,072 tokens), so expect it to sit up to about 3% below what the first machine would read. The value is not
adjusted and the shipped rows are kept.

[`README.md`](README.md) has the model, the measurements and what is open.

## Known limits

**Attention: the projection against batches off the grid.** Median error (worst). A group passes with a median within 5% and every
batch within 10%:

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

- **Independence.** That the device splits whole tiles was found after looking at set d, so the H200's pass there is not an
  independent validation. Set r was read once, after the model was final, and nothing was changed because of it.
- **Few batches.** With four to six per group, the range of a group's errors holds its true median with about 88% to 97%
  probability. The H200's `c32_decode` and `c32_mixed` pass, but their ranges in set r cross 5%.
- **Unequal lengths are priced as equal ones.** A batch is read from rows of one equivalent length. A 64-decode batch of mean length
  2,025 tokens is read at 2,515: 230.1 us predicted and 204.4 us measured on the H100, 205.5 and 199.0 us on the H200. All its
  requests get one split and 64 decodes is a grid point, so neither explains the miss. Over the six batches of `c64_decode` the
  H100 is predicted 11.6% slower than the H200 and measured 3.6% slower: rows of equal length are that much slower on the H100, the
  real batches are not. Reading at the plain mean length is no fix: 15.6% low on the H100 (14.8% in an independent recomputation;
  the difference was not traced). Why the hardware does so is not known.
- **No single-step guarantee holds past 2,048 tokens with many short prompts.** One of six such batches reads 47% (H100) and 49%
  (H200) high. Such steps never occur in the Hopper captures or the public presets, whose budget is 2,048 tokens. In B200 captures
  at 4,096 and 8,192 tokens, 0.2% to 14% of the steps passed 2,048 tokens with more than two prompts, and in none were all prompts
  256 tokens or shorter. Larger budgets are allowed.
- `SHARED_WORK_WEIGHT` (0.1) was fitted to PR #111's 1,722 rows. It only places a batch on the grid and does not multiply a time.

**Kernels that read low against the captures,** share of a decode step and error:

| Operation | H100 | H200 |
|---|---:|---:|
| `gdn.qkvz` (FP8) | 8.5%, -2.3% | 7.4%, -4.0% |
| `gdn.out_proj` (FP8) | 4.3%, -17.3% | 3.7%, -14.6% |
| `gqa.qkv_proj` (FP8) | 2.6%, -2.2% | 2.3%, -2.6% |
| `gqa.o_proj` (FP8) | 1.3%, -12.0% | 1.2%, -8.5% |
| `input_norm` | 1.5%, -18.5% | 1.7%, -20.5% |
| `ffn.post_attention_norm` | 1.1%, -25.8% | 1.2%, -24.9% |

The rows and the captures come from different engine builds. The FP8 projections have the same source in both, which gives no reason
for the gap. The norms are generated by torch, whose version differs: a candidate, not a shown cause. The README compares every kind.

## Test Plan

```bash
just test-cpu
just test-presets
just test-arch-golden
```

- `--export-missing` for an H100, an H200 and a B200 preset of this model.
- `fa3_varlen_attention` against 102 measured batches per GPU that are not on the grid.
- Kernel time against PR #111's captures, all four cases on both GPUs, at multiplier 1.0.

## Test Result

The Python, preset, Rust and public entry point results are from the branch with main at `67ec861a7` merged. The others are from
before that merge, on main at `d84bda449`.

- **Python, CPU tier:** 7,367 passed, 32 skipped. **Preset tier:** 306 passed, 1 skipped.
- **Rust** (`just test-cpu`): 2,274 passed.
- **Arch goldens:** 686 tests, 4 fail, the same four that fail on main (three of `kimi_k31`, one of `fused_fp8_qkv_kv_cache`).
- **Goldens recorded,** only this model's:
  - new: the H100 and the H200, each used by its alignment pack and both public presets;
  - renamed, same content: the three B200 entries, whose keys now start with `gpu=NVIDIA B200`.

  In `coverage.tsv` only this model's rows are written. The generator also rewrites about 250 rows of other models, on main as well.
- **Missing rows:** 0 for the B200, the H200 and the H100. The H100's end-to-end reports are the same, value by value, with and
  without the row at 262,144 tokens.
- **B200 against main** (`d84bda449`): 47 prediction cases, some past 131,072 tokens, and the sim members are equal value by value.
- **Public entry point:** `/predict` and a `diverse_100` replay through `/simulate` answer for the B200, the H200 and the H100.
  A missing or unknown `gpu` answers 400.
- **Kernel time against the captures, signed / absolute:** H100 -1.6 / 1.7%, H200 -1.4 / 1.9%.
- **End to end at multiplier 1.0,** simulated against measured. All eight cases can be compared. TTFT and TPOT are the engine's own:

| Case | Output tok/s | TTFT p50 / p90 / p99 | TPOT p50 / p90 / p99 |
|---|---:|---:|---:|
| H100 03 | +4.0% | +0.3 / -3.3 / -3.0% | -1.9 / -0.3 / -1.5% |
| H100 04 | +1.8% | **-19.1** / -2.4 / -2.3% | +1.2 / +0.6 / -0.3% |
| H100 05 | +4.8% | +6.4 / -1.4 / +0.0% | -4.0 / -4.6 / -6.8% |
| H100 11 | +2.5% | -2.1 / -2.2 / -2.2% | -3.1 / -3.8 / -3.0% |
| H200 03 | +4.0% | **+19.0** / -3.7 / -3.3% | -3.1 / -2.8 / -3.0% |
| H200 04 | +2.4% | **-19.8** / -3.6 / -3.0% | -0.3 / -1.0 / -1.6% |
| H200 05 | +4.9% | +9.3 / -4.2 / -2.6% | -5.4 / -8.4 / -3.7% |
| H200 11 | +1.7% | -2.0 / -1.2 / -1.2% | -1.0 / -1.8 / -1.9% |

  - **H200 03, +88 ms (462 to 549 ms):** the median falls in a gap of the distribution. Request by request the simulation is 22 ms
    early (median).
  - **04, -243 ms (H100, 1,269 to 1,027 ms) and -248 ms (H200, 1,254 to 1,006 ms):** a real difference, not one of the 32 requests
    that arrive together. The other 96 alone are 141 and 126 ms early on average, where a step takes about 200 ms. The engine takes
    about one step longer from scheduling a request to its first token. That fits an engine that schedules a step ahead, but the
    captures do not record it, so the cause is not shown.
- **Measured GPU cycle over critical path** (03, 04, 05, 11): H100 1.0187, 1.0168, 1.0334, 1.0154; H200 1.0199, 1.0148, 1.0339,
  1.0203. No preset uses them.

Not run: a new capture with the reference image, `diverse_100` against a capture, and `just test-gpu`.

## Dependencies

None.
