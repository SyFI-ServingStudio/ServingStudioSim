# Hy4.1-flash evidence (B200, SGLang, TP2 with DFly)

One deployment of `RadixArk/Hy4.1-flash-NVFP4` on 2x B200: tensor parallel over both GPUs, and the DFly draft that ships in the
checkpoint with 7 draft tokens. Text only. The BF16 and INT4 checkpoints, data-parallel attention with expert parallelism over 8 GPUs, serving
without the draft, and other GPUs are not modeled. Captures and logs stay in `logs/20270101_*` (untracked).

## Deployment

SGLang's own Hy4.1-flash image, at the digest in `reference_engines/sglang-hy41/BASE.yaml`, with one patch that records what each step
ran. Chunk 8192, 128 running requests, context 131136, BF16 KV cache of 42.37 GiB per GPU, read from the server log. The
capture replays `trace/diverse_100.csv` at its recorded arrival times, at most 64 requests at a time.

## How the model is priced

| Feature | Engine | Simulator |
|---|---|---|
| Steps | Draft and verify are one CUDA graph. Prefill is eager and never shares a step with verify. | One step with both for verify, one for prefill; the worker never mixes them. |
| Attention | 42 layers of gated MLA: 12 index layers attend to 2,048 selected tokens, 30 window layers to the last 512. | `dsa_sparse_mla_attention:sglang_flashmla_bf16`, one launch per layer with the learnable sink. 16 heads per GPU in index layers, 32 in window layers. |
| Index | Keys of 4 tokens are pooled into one; the logits kernel scores every pool. | `dsa_pooled_logits_decode` and `dsa_pooled_logits_prefill`, priced by each request's real length. |
| Residual | 4 streams mixed by gates at every layer boundary. | `hc_fused_post_pre_rms_norm`: the write-back, the next mix and both norms are one launch. |
| Experts | 41 layers of 512 experts, top 16, NVFP4; routing runs inside the launch. | `nvfp4_fused_moe:flashinfer_trtllm_sm100_sglang` on the routes of the diverse_100 capture. |
| Linears | BF16. SGLang picks a tuned kernel, its own CuTe kernel or `F.linear` by the row count. | `single_gemm:sglang_bf16_dispatch` calls SGLang's linear, so a row follows the same rule. |
| Engram | Table lookups on the GPU before layers 1, 11, 21 and 31. | `elementwise`, priced by bytes. |
| Draft | 5 dense layers, then 7 correction steps one after the other. | The same calls. Acceptance by output position, from the capture. |

New kinds: `dsa_pooled_index_cache_write`, `dsa_pooled_logits_decode`, `dsa_pooled_logits_prefill`, `hc_fused_post_pre_rms_norm`,
`mla_rope_cache_write_query_concat`. `logits_topk_by_width` is a new way to read the existing `logits_topk` rows.

## Check 1: kernels

| Steps | Phase | Kernel signed | Kernel absolute | Coverage | Multiplier |
|---:|---|---:|---:|---:|---:|
| 2,803 | all | +2.96% | 4.67% | 99.92% | 1.0133 |
| 2,670 | verify (with draft) | +7.01% | 7.27% | 99.92% | 1.0133 |
| 133 | prefill | -1.64% | 1.72% | 99.92% | 1.0133 |

The label rules are not written by hand. `alignment.kernel_order` pairs each captured launch with the program's call, and
`label_rules/make_rules.py` derives the rules from those pairs.

## Checks 2 and 3: host gaps and end to end

The end-to-end simulation runs with multiplier 1.0, because the 1.0133 comes from this same capture.

| Metric | Simulated | Measured | Error |
|---|---:|---:|---:|
| TTFT mean | 1,375.5 ms | 1,450.7 ms | -5.2% |
| TTFT p50 | 776.8 ms | 856.5 ms | -9.3% |
| TTFT p90 | 3,883.2 ms | 3,894.4 ms | -0.3% |
| TTFT p99 | 5,003.3 ms | 5,153.2 ms | -2.9% |
| TPOT mean | 29.0 ms | 28.7 ms | +0.9% |
| TPOT p50 | 4.4 ms | 4.3 ms | +2.5% |
| TPOT p90 | 25.2 ms | 27.2 ms | -7.4% |
| TPOT p99 | 292.4 ms | 292.3 ms | +0.1% |
| E2E mean | 6,136.6 ms | 6,236.6 ms | -1.6% |
| E2E p50 | 3,999.1 ms | 3,875.3 ms | +3.2% |
| E2E p90 | 17,532.8 ms | 17,351.3 ms | +1.0% |
| E2E p99 | 25,781.5 ms | 28,366.3 ms | -9.1% |
| Output tokens/s | 1,089 | 1,105 | -1.4% |

## Misses and their causes

Only the scheduled KV is out of tolerance.

| Item | Cause | Checked by |
|---|---|---|
| Scheduled KV per step -3.70% (limit 1%) | The pack gives every request one acceptance curve by output position. Requests with 8k-64k tokens of context accept fewer drafts than that curve, so the simulator finishes them in fewer steps. | The same simulation with each request's own observed acceptance, three seeds each: -3.70% becomes -0.22%, and E2E p99 -8.4% becomes -1.7%. |
| TTFT p50 -9.3% | The CPU launches the kernels of a prefill step one at a time, which takes about 100 ms however short the prompt is. In the shortest prefill steps the GPU is busy for about a fifth of that. The simulator prices GPU time only. | GPU idle time in the captured prefill steps; the gap per request is 80-90 ms in the median at every prompt length below 32k. |
| Verify steps +7.0% | Launches overlap: 12.6% of the launch time of the verify steps is already covered by the launch before it. The simulator adds launches one after the other. | Against the sum of the launches the simulator is at -5.0%. |

TTFT does not change with the acceptance used: p50 is the same in both sets of runs.

## Known gaps

- Experts in verify steps read 9-16% below the launch itself. The cause is not known. Draft tokens may reach more experts than the
  corpus, which holds accepted tokens only.
- Index top-k in verify steps reads 15-28% above the launch, and RoPE with the cache write 24-33%: rows are timed from a cold L2, and in the engine
  the inputs were just written. The width of the top-k rows is not the cause: 262,144 and 32,896 columns take the same time.
- Engram's combine is an `elementwise` price and reads about 65% low. It is 0.4% of a verify step and 0.6% of a prefill step.
- A prefill step that packs several prompts scores all their rows together, cut into launches by a byte budget, and attends in one launch.
  Each is priced as the single chunk that reads as much, which is exact for one prompt. The scoring also fills the
  columns between a short prompt's own keys and the longest prompt's; the price leaves that out. With two or more prompts in a step (16 of 133) the scoring launch reads about 10% low on average, and 68% low in the one step
  where a 191-token chunk at position 122,688 shares the launch with 2,962 tokens of short prompts.
- An attention launch takes as long as its longest request while every row has an SM. Past that, from 19 running requests on, the time
  of uneven requests is a bound that no capture has checked: the largest verify step here held 13.
- In the captured graph SGLang reduces 8-16 MiB buffers with another kernel than smaller ones. Only Engram reaches that, at about 35-68 running
  requests, and it has no rows.
- The 2-GPU `nccl` rows of `all_reduce` up to 64 KiB are older than this work and slow: remeasured, 4 KiB takes 10.8 us and not 97.4,
  8 KiB 11.3 and not 29.3. Other models read them, so they stay as they are here. The barrier before sampling reads them, which adds about
  0.8% to a verify step.
- The capture patch reads each running request's length back from the GPU before a verify: 0.11 ms per step on average here, more with more
  requests. It is part of the measured step. Remove it before the alignment Phase 2 cases with up to 128 requests.
- Experts are tuned up to 1,024 rows, which is 128 running requests. With another `max_running_requests` SGLang tunes up to another row count, and the
  rows between the two counts are not what it runs.
- Prefill chunks of 16 tokens or fewer are priced with the matrix multiply that SGLang takes inside a graph, and prefill runs outside one. One prefill
  step in 290 was that short.
- Index keys past position 105,616 take a slower sine and cosine path that has no rows.
- The routing corpus holds accepted generated tokens. Prefill steps use the same routes.

## Changes that reach other models

None of these changes a price of another model; the arch goldens hold them to that.

- `all_reduce`, `single_gemm`, `dsa_sparse_mla_attention` and `nvfp4_fused_moe` get grid points for the new backends only.
- The SGLang capture reads speculative acceptance from the step records, and can record per-token expert routes.

## Reproduce

```bash
cd presets/alignment/hy41_flash_nvfp4_b200_sglang_dfly && uv run python make_pack.py
uv run python -m launcher alignment-campaign check --pack hy41_flash_nvfp4_b200_sglang_dfly
```

The `operate-run-alignment` skill has the commands of alignment Phase 1; run them with this pack.
