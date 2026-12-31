# GLM-5.4 evidence (B200, vLLM, DP8 attention and EP8 experts)

Two deployments of `Inferact/GLM-5.4-NVFP4` on 8x B200: plain decode, and DFlash2 with 7 draft tokens
(`Inferact/GLM-5.4-DFlash2`). The checkpoint's own MTP head, PD disaggregation and GPUs other than B200 are not
modeled. Captures and logs stay in `logs/20261231_*` (untracked).

## Deployment

vLLM nightly `c314ea5e` with the six patches of `reference_engines/vllm-nightly/`; chunk 2048, `max_num_seqs` 64,
`max_model_len` 131072, NVFP4 KV cache. The KV pool is 80.13 GiB per GPU without speculation and 74.64 GiB with DFlash2, read
from the server logs. Both captures replay `trace/diverse_100.csv` at its recorded arrival times.

## How the model is priced

| Feature | Engine | Simulator |
|---|---|---|
| Looped layers | 26 layers, then 28 layers run twice, then 24: 78 layers, 106 visits. | The program visits a layer once per cycle. Repeated visits read the same weights. |
| Second cycle | Reuses the first cycle's top-k and adds a 128-token window with its own KV. | Two attention launches and a merge in a step with prefill, one launch over both banks in a decode step. The window's KV is a per-request constant. |
| Sparse attention | 21 layers run the indexer (top 2048); the others reuse its result. | `dsa_sparse_mla_prefill` and `dsa_sparse_mla_attention` over the NVFP4 cache. |
| Precision | Experts NVFP4; projections, indexer q/k and the shared expert MXFP8; norms, router and head BF16. | The same per launch. |
| Experts | DeepGEMM MegaMoE, with the shared expert and the exchange inside. | `mega_moe` with an MXFP8 shared expert, on the routes of the published diverse_100 capture. |
| DP padding | Every rank runs the CUDA graph size of the busiest rank. | The same rule as GLM-5.2 with DP attention. |
| DFlash2 | 5 draft layers, taps before visits 82, 88, 94 and 100 and after the last. | The shared DFlash2 draft; acceptance by output position, from the capture. |

New kinds: `attention_state_merge`, `batched_gemm_group_fp8_quant`, `dsa_mqa_topk_prefill`, `mla_norm_rope_cache_write`,
`mla_query_rope_fp8_quant`, `moe_grouped_topk`, `moe_nvfp4_input_staging`.

A launch of the two sparse decode kernels takes at most 65,535 rows, because a CUDA grid dimension ends there.

### Rows of the decode attention

Both decode kernels step up in time with the row count, and a line between far points hides the step. With two key banks, 24 rows
take 73.6 us, as long as 32 (74.1) and not halfway from 16 (41.3). A verify step has 8 rows per request, so its grid has the
points on both sides of each step. `flashinfer_prims_ts_nvfp4` is measured on the plan vLLM makes for the next CUDA graph size.

### Indices of the prefill attention

The rows of the whole-context prefill launch use scattered indices (`unique_scattered_pages`). In the capture the launch takes 7%
longer at a prefix above 40k than below 8k. Alone on a GPU it takes 361 us at a 34k or 80k prefix when every query reads
the latest 2,048 tokens, and 370 and 397 us with scattered ones. A random choice per query gives the same times. The change
moved the plain kernel error from -5.4% to -4.0% and its mean TPOT error from -17% to -9%.

## Check 1: kernels

| Deployment | Steps | Phase | Kernel signed | Kernel absolute | Coverage | Multiplier |
|---|---:|---|---:|---:|---:|---:|
| Plain | 987 | all | -4.00% | 4.24% | 99.68% | 1.0039 |
| Plain | 662 | decode | +0.54% | 0.64% | 99.68% | 1.0039 |
| Plain | 325 | mixed | -5.06% | 5.08% | 99.68% | 1.0039 |
| DFlash2 | 512 | all | -4.91% | 4.93% | 99.70% | 1.0045 |
| DFlash2 | 213 | decode | -0.72% | 0.76% | 99.70% | 1.0045 |
| DFlash2 | 299 | mixed | -5.39% | 5.41% | 99.70% | 1.0045 |

These steps ran with every rank busy. In a mixed step, read only the total. The Analyzer's per-operation table and breakdown
plot take the measured side from one GPU, often an idle one that waits inside MegaMoE, and the simulated side from the GPU
that runs the prefill.

## Checks 2 and 3: host gaps and end to end

The GPU is idle between kernels for 0.4-0.7% of a step. The end-to-end simulation leaves this out (multiplier 1.0): both cases are
in the pack, and a multiplier must come from another workload.

| Deployment | Metric | Simulated | Measured | Error |
|---|---|---:|---:|---:|
| Plain | TTFT mean | 2,295.3 ms | 2,283.1 ms | +0.5% |
| Plain | TTFT p50 | 797.6 ms | 914.6 ms | -12.8% |
| Plain | TTFT p90 | 6,853.5 ms | 7,233.0 ms | -5.2% |
| Plain | TTFT p99 | 10,610.8 ms | 10,983.9 ms | -3.4% |
| Plain | TPOT mean | 65.2 ms | 72.0 ms | -9.5% |
| Plain | TPOT p50 | 48.3 ms | 51.9 ms | -6.9% |
| Plain | TPOT p90 | 149.9 ms | 166.2 ms | -9.8% |
| Plain | TPOT p99 | 177.8 ms | 182.5 ms | -2.6% |
| Plain | E2E mean | 44,145.0 ms | 45,126.0 ms | -2.2% |
| Plain | E2E p50 | 15,645.9 ms | 17,532.8 ms | -10.8% |
| Plain | E2E p99 | 206,390.6 ms | 204,664.4 ms | +0.8% |
| DFlash2 | TTFT mean | 2,092.8 ms | 2,214.2 ms | -5.5% |
| DFlash2 | TTFT p50 | 675.8 ms | 873.3 ms | -22.6% |
| DFlash2 | TTFT p90 | 6,912.3 ms | 6,767.0 ms | +2.1% |
| DFlash2 | TTFT p99 | 10,338.5 ms | 11,006.9 ms | -6.1% |
| DFlash2 | TPOT mean | 30.5 ms | 31.3 ms | -2.7% |
| DFlash2 | TPOT p50 | 16.3 ms | 19.3 ms | -15.7% |
| DFlash2 | TPOT p90 | 73.7 ms | 73.8 ms | -0.2% |
| DFlash2 | TPOT p99 | 93.9 ms | 94.5 ms | -0.6% |
| DFlash2 | E2E mean | 17,560.4 ms | 18,291.5 ms | -4.0% |
| DFlash2 | E2E p50 | 8,541.3 ms | 10,682.2 ms | -20.0% |
| DFlash2 | E2E p99 | 89,316.3 ms | 95,654.8 ms | -6.6% |

Read the mean and the whole distribution, not the median alone: with 98 requests it moves with small
changes of timing. For DFlash2, multipliers from 1.0 to 1.0045 move the TPOT p50 error between -7% and -16% and the mean error between
-1.3% and -2.7%. Seven other acceptance seeds give a mean error of -3% to +8%.

## Misses and their causes

- `dp8_c2048_s64/01_dp8_diverse_100` **decode_batch_mean_pct** -1.62% exceeds 1
- `dp8_c2048_s64/01_dp8_diverse_100` **iterations_pct** +1.64% exceeds 1
- `dp8_c2048_s64/01_dp8_diverse_100` **prefill_tokens_mean_pct** -1.62% exceeds 1
- `dp8_c2048_s64/01_dp8_diverse_100` **scheduled_kv_mean_pct** -1.62% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **decode_batch_mean_pct** +5.47% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **iterations_pct** -6.00% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **prefill_tokens_mean_pct** +6.38% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **scheduled_kv_mean_pct** +8.29% exceeds 1

| Item | Cause | Checked by |
|---|---|---|
| Mixed steps read 5% short | Several rows are timed from a clean L2, while the engine's kernels read what the previous kernel left dirty: `mla_query_rope_fp8_quant` 36.6 us alone, 52.2 us after the multiply that writes its input, 52.6 us in the capture; the join copy 37.4, 45.0 and 45.1 us. The attention kernel also slows by about 3% when it runs for 5 s at the 1000 W cap. At a 34k prefix about 8% of its time has no explanation yet. | One-GPU probes of the same callables |
| Decode steps with fewer than 12 requests read 7-8% long | The nightly's kernels start before the previous one ends. In steps of 4-7 requests the kernel times of a rank add up to 113% of its span; the simulator adds them one after the other. Steps with 24 or more requests are within 1.2%. Check 1 does not show this, because it leaves out steps with an idle rank. | Overlap of the capture's launches; step time by batch size in the run without nsys |
| Plain: iterations +1.6%, and the per-step means -1.6% | The total work is the same in slightly more steps: decode steps and prefill steps have the errors above in opposite directions. Not isolated further. | - |
| DFlash2: iterations -6.0%, per-step means +5.5% to +8.3% | Acceptance differs between requests: long requests emit 3.6 to 7.6 tokens a step, and the simulator gives every request one curve by output position (5.3 to 5.9). The verify steps summed over requests are within 0.9%. 24 acceptance seeds all give -4.8% to -9.5%. The GLM-5.3 DFlash2 pack has the same limit. | Per-request step counts; seeds |

## Known gaps

- The draft's attention is priced with FlashAttention 2 rows (`flashinfer_attn_rect`); the engine runs FlashAttention 4 in BF16. The
  draft takes about 2% of GPU time.
- In a step with prefill the engine attends to each key bank of the later cycle with an LSE output, and a small kernel finishes
  the partials (`_finish_dcp_partials`). The rows have no LSE output and that kernel is not priced; its time is not measured.
- The fused score and top-k of a chunk with several requests is priced at their mean key count. The kernel waits for the longest
  request in each wave, so a chunk that mixes long and short requests reads short.
- Decode attention at 40 rows or more per GPU is measured but was not checked against a capture: the pure decode steps of both
  captures are smaller.
- The decode attention rows read the last slots of the cache for every query. In the engine the top-k is scattered, and the window
  slides along the rows of a verify step. The effect on time was not measured for the decode kernels.
- The 278 two-bank decode rows with every slot valid were measured with both banks in one cache; the other 309 have a cache for each.
  Where the two sets meet, at 2,176 tokens, 20 pairs differ by 0.45% in the median and 1.24% at most.
- MegaMoE rows at 1,024 and 1,536 tokens moved by 2-6% between profiling runs.
- About ten positions per capture have no label where a repeated layer is cut (`q_b` against `indexer.q_proj`, and one router).

## Reproduce

```bash
cd presets/alignment/glm54_nvfp4_b200_dp8_ep8 && uv run python make_pack.py
uv run python -m launcher alignment-campaign check --pack glm54_nvfp4_b200_dp8_ep8
```

The `operate-run-alignment` skill has the commands of alignment Phase 1; run them with this pack.
