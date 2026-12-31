# feat: DeepSeek-V4.1-Flash with DSpark on SGLang, four RTX PRO 6000

## What can be used

One deployment runs: `draft_presets/rtxpro6000_sglang_tp4_ep4_dspark.yaml`, SGLang 9d547e19 with this repository's
patches on four RTX PRO 6000, `fabric: pcie`, with an **approximate** Engram lookup that the preset names itself. It is
a draft, outside `presets/public/`.

**No server of 9d547e19 was captured.** So there is no end-to-end or scheduled-KV alignment, and no acceptance gate was
passed or failed. TTFT and TPOT here are predictions. The comparison with v0.5.23 is history only.

**Against PR #128's v0.5.23 capture of case 07 our times are lower**: 184.8 against 204.0 ms of GPU busy time for a
2,048-token prefill (9% less), and 57.2 against 67.6 ms for the comparable kernels of a decode step of 16 requests (15%
less; a sum over kernels, not busy time). The versions differ, so this is not an error figure
([details](#against-pr-128s-captures)).

| Part | State |
| --- | --- |
| Kernel rows for `fabric: pcie`, 3,138 of 3,174 | Measured |
| Engram lookup, 36 of the 3,174 | **Approximation**: one GPU alone on a table in its own process's anonymous memory |
| The engine's shared Engram table (`sglang_triton`, the arch's default), 36 rows | **Missing.** A preset that names no backend fails for them |
| `fabric: pcie_p2p`, 61 rows (19 all-reduce, 42 all-gather) | **Missing.** P2P has no price. No number for `pcie` stands for it |
| Draft expert routing | Borrowed from target layers 37 to 39, offset 0. How much it moves the result is not measured: the other three choices lack 214 rows |
| Acceptance on diverse_100 | Assumed: 2.49 tokens per verification, measured on enwik9 prompts of up to 4,096 tokens |
| SGLang v0.5.23's cases at their context length of 16,384 | 72 rows missing, so the index selection of a decode step and all requests are not compared |
| R6 and R7 | **Not available.** NVIDIA publishes no dense BF16 peak for the Server Edition ([below](#simulation)) |

## Purpose

Port of Yile Gu's original implementation (PR #128) to the program structure that `main` has now: SGLang serves
DeepSeek-V4.1-Flash on four RTX PRO 6000 (TP4 attention, EP4 experts, DSpark with 6 draft tokens, 16 requests). The
program follows SGLang 9d547e19 with this repository's patches. The original's captures and findings are used here.

What it adds:

- **Arch** `deepseek_v41_sglang_dspark`, with its verify, draft and prefill programs. It takes greedy requests only,
  and its worker never mixes prefill and decode in one step.
- **Kernels**: nine new kinds and the SGLang backends of the kinds that existed, among them the SM120 CUTLASS MoE.
- **3,174 `profile.db` rows** of the RTX PRO 6000. No row of another GPU changes, and no time multiplier is used.
- **Work labels**: the location map `deepseek_v41_sglang`, for R6 and R7.
- **`alignment.kernel_order`**: each launch now counts for at most one listed kernel, and what the capture cannot
  decide is reported as undecided.
- **Draft presets** ([`draft_presets/README.md`](draft_presets/README.md)), and
  [`compare_with_v0523.py`](compare_with_v0523.py), which puts our prices beside PR #128's captures.

### Corrections to the original program

Read from the source of 9d547e19:

| # | PR #128 | Engine |
| ---: | --- | --- |
| 1 | One norm over q-a and kv | A norm on q-a only; the kv norm is inside the KV store launch |
| 2 | Draft: q-a and kv in one GEMM of 1,792 | Two GEMMs, 1,280 and 512; the second one and its store run on a side stream |
| 3 | Draft context KV: one GEMM and one store | `main_proj`, a norm, one stacked GEMM of 1,536, three stores |
| 4 | Compressor of layer 20 writes FP32 | A BF16 GEMM at ratio 1; only ratio 2 writes FP32 |
| 5 | mHC post, then combine and norm, everywhere | One fused launch in the target; two in the draft and before the Engram layers |
| 6 | No mean of the four streams after layers 37 to 39 | One launch each, the input of `main_proj` |
| 7 | Verification without its accept launches and logits cast | Argmax, accepted length, output tokens, and one cast to FP32 |
| 8 | Markov step gathers a small record and broadcasts the token | Gathers the whole FP32 shard and selects twice over the full vocabulary; no broadcast |
| 9 | Page mark and split as one placeholder | Part of the attention call, at every row count |
| 10 | Query RoPE inside the store placeholder | In place at 16 heads; the draft then copies into 64 |
| 11 | 24 launches priced by byte count | A measured kernel each |
| 12 | Shared Engram table through `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` | That flag now gives each rank its own part; the shared table needs `"replication": "per_node"` |

## Engram table: which deployments exist

The tables of layers 1 and 14 hold 384,006,168 and 384,016,682 rows of 264 bytes: 94.4 GiB each, 188.8 GiB together.
SGLang 9d547e19 can keep them in host memory in two ways. They are two deployments; the rows of one never stand for the
other.

| | One table per host | One part per rank |
| --- | --- | --- |
| `--engram-config` | `{"placement":"cpu","replication":"per_node"}` | `{"placement":"cpu"}` |
| Here | `engram_placement: host_shared` | `engram_placement: host_private` |
| Memory | 188.8 GiB, mapped by all four ranks | 47.2 GiB per rank, 188.8 GiB for the host |
| A lookup | Every rank reads all 24 hash columns | A rank reads its 6 columns and writes zeros for the rest; an all-reduce adds the four |
| Huge pages from | `transparent_hugepage/shmem_enabled` at `advise`, `within_size` or `always` | `transparent_hugepage/enabled` at `madvise` or `always` |
| On the RunPod hosts of this work | `never`: the engine starts, on 4 KiB pages, and warns of lookups about ten times slower. The runner refuses to time that | `madvise`: works |
| Missing rows | 36 `sglang_triton` | 36 `sglang_triton`, others than on the left |

The memory is the tables alone. The checkpoint's page cache and the processes come on top and were not measured. A
container cannot change either setting; both belong to the host.

**The approximation** `sglang_triton_anonymous_table` runs the shared table's lookup, all 24 columns, on anonymous huge
pages. It leaves out that four ranks read one table at once, and that they may sit on several NUMA nodes. In PR #128's
capture on huge pages (v0.5.23, four ranks) the gather takes 0.36 ms of a decode step of 14 requests and 4.29 ms of a
2,048-token prefill; our rows give 0.43 and 4.95 ms, and also time the sort of the ids, which the capture counts
elsewhere. The lookup is 1.0% of the kernel time in the simulation below.

Ways to a deployment without the approximation, none decided here:

1. **Measure `host_private`.** 18 token counts from 1 to 2,048 for each of the two parts (96,001,542 and 96,004,170
   rows, 23.6 GiB each). One card is enough, on a host like those already used. The 36 rows of the approximation took
   100 s with a table four times as large; the instance with its setup ran 12 minutes. The 36 missing rows are all this
   deployment lacks: the draft preset with `engram_placement: host_private` and no backend entries lacks 36 of 3,174
   specs, all of them `engram_lookup`. The all-reduce that adds the four ranks' rows (`fabric: pcie`) is already
   measured.
2. **Measure `host_shared`.** The same token counts on the whole tables, also with one card, but on a host whose
   `shmem_enabled` allows huge pages. No RunPod host of this work does. PR #128's Massed Compute host did; whether such
   a host can be rented now was not checked.
3. **Keep the draft** as it is, unpublished.

## Hosts

| | Rows of this PR | PR #128's first host | PR #128's second host |
| --- | --- | --- | --- |
| Where | RunPod: four cards in EU-RO-1, single cards in other sites | Massed Compute | RunPod |
| GPU to GPU | No P2P: NCCL reported `SHM` for every pair (`pcie`) | No P2P (`pcie`) | P2P (`pcie_p2p`) |
| All-reduce of 16 MiB | 0.88 ms | 1.40 ms | 0.84 ms |
| Used for | Every price | Case 07: kernels and requests | Cases 20 and 21: kernels only |
| Shared Engram table | Not possible with huge pages | 100% huge pages | 4 KiB pages |

`pcie` is therefore not one speed: at 16 MiB the first host needs 1.6 times what ours does. All-reduce is 27% of our
2,048-token prefill, so TTFT holds for hosts like ours. That our `pcie` rows lie near the P2P host's says nothing about
P2P.

## How the rows were measured

Each row records the version it was measured with:

| Commit | In this PR's history | Rows | What |
| --- | --- | ---: | --- |
| `11563c245` | No | 2,762 | Everything not listed below |
| `31a579379` | Yes | 228 | `dense_indexer_select_decode` and `_prefill` |
| `c42a03398` | Yes | 92 | `engram_gate`, `mhc_mix_stats_sinkhorn`, `mhc_post_combine_rms_norm`, half of `mhc_combine_rms_norm` |
| `a15681852` | No | 54 | BF16 `single_gemm` |
| `14b3f0256` | No | 38 | `engram_lookup`, and `nvfp4_fused_moe` at 524,288 and 1,048,576 tokens |

The three commits marked "No" belong to a separate local measuring branch and cannot be checked out from `main`. The
other two have the same `profiling/profilers/` as this PR. What the measuring branch (`11563c245`) has and this PR has
not:

- **A probe of the loaded state**, switched on by an environment variable. Before a compute kernel is timed, the card
  works until a BF16 matmul of 4,096 x 4,096 reads within 3% of the expected time, for at most 40 s. The probe reads
  again afterwards, and a try outside the range is repeated. Collectives and copy-engine transfers only get the work
  before, with no check after.
- **One limit on tries for all reasons.** There a window with too much idle time and a card outside its state use up the
  same number of tries. Here the same number applies to idle windows alone.
- **No power reading.** Both fail when no try has one. There, a row whose earlier tries had readings is kept with a
  warning.
- **Two more fields per trace line**: the GPUs and the wall clock.

It also lacks changes that this PR has in four files under `profiling/runners/`:

| File | This PR adds | Effect on the time |
| --- | --- | --- |
| `embedding/embedding_row_gather.py` | Bandwidth counts only the ids that read a row | None: only the bandwidth is computed differently |
| `embedding/engram_sglang.py` | A diagnostic line while the table is set up | None: it is printed before the timing |
| `gemm/sglang_bf16_dispatch.py` | A BF16 output is checked by its RMS and largest error | None: a check before the timing |
| `moe/mxfp4_mxfp8_cutlass_fused_moe.py` | `torch.cuda.empty_cache()` before the timing, for memory | None expected, because three untimed calls follow. Not measured. The two rows of `14b3f0256` have it |

**A new measurement with this PR's code cannot be compared directly with these rows.** On an RTX PRO 6000 nothing brings
the card to its loaded clock first, so compute-bound kernels may read slower; the two levels in the captures are about 7%
apart. One rule for all GPUs is separate work, and this PR does not add the probe.

State of the card and quality of the rows:

- **Clock.** Compute-bound kernels run on two levels. In PR #128's captures the FP8 GEMMs of a card are about 7% slower
  for the first 5 to 24 s, and most cards then stay fast. 2,432 rows were taken with a probe that shows the card at its
  loaded clock (2,422 MHz). The cause of the change is not known; temperature is a guess.
- **422 rows have no such probe** ([`no_loaded_probe_422.tsv`](no_loaded_probe_422.tsv)): 386 rows of `rms_norm`,
  `moe_topk_softplus_sqrt`, `elementwise`, `clamped_swiglu` and `mhc_post`, taken at about 2,325 MHz with driver
  595.112.13, and the 36 Engram rows, at about 2,370 MHz. For 404 of them the median SM clock is below 2,380 MHz. Their
  time at the loaded clock was not measured. **The message of commit 9d1e7a171 calls them independent of the clock;
  that is withdrawn.**
- **What that may change**, as an estimate and not a limit: 0.17% of the GPU busy time of a 2,048-token prefill if time
  goes with the inverse of the SM clock (about 4%), 0.20% with the ratio of the two levels in the captures. For a
  decode step of 16 requests, 0.07% and 0.11%. Batches over 2,048 rows have no capture and no estimate. Direct evidence
  exists for two `elementwise` points only, 3.6% and 4.0% slow. The 23 repeated `mhc_post` rows came out at 1.001 of the
  old ones, probably at the same low clock both times, so they do not show that the kernel is insensitive.
- **320 rows of `31a579379` and `c42a03398`** have no evidence of the loaded state either. All rows but the 386 are of
  driver 595.112.07.
- **208 rows carry the timer's warning.** For 61 rows the three readings differ by more than 1%, for six of them by 4%
  or more. They were kept after a second review.

## Test Plan

- `just test-arch-golden "" 8`, `just test-presets 8`, `just test-cpu 8`
- From a clean clone of the tracked files, without a GPU: the commands in
  [`draft_presets/README.md`](draft_presets/README.md), and the same preset without its `backends` entries
- `compare_with_v0523.py` on cases 07 and 20 of PR #128
- `python -m alignment.kernel_order` on PR #128's peer-to-peer capture, and on the captures of three other models

## Test Result

At `25110917e`, which has all the code and rows of this PR; only this text changed after it.

- `just test-arch-golden "" 8`: 708 passed, 4 failed. **The same four fail on `main` at `51f4f995a`** (692 passed, 4
  failed), and each prints the same lines there (thread ids aside):

  | Test | Message |
  | --- | --- |
  | `kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark` | Prices turned to `no_coverage`: rows are missing |
  | `kimi_k31::tests::no_profile_rows_are_missing` | `moe_ep_quantized_all_gather` 84/84, `moe_ep_reduce_scatter` 84/84 |
  | `kimi_k31::tests::the_schedule_agrees_with_the_evaluation` | `MissingEntry` for `moe_ep_quantized_all_gather` |
  | `past_grid_tests::kernels_say_truly_what_their_price_past_the_grid_rests_on` | `fused_fp8_qkv_kv_cache` says `Rough`, its tables show `Untested` |

  The past-grid test collects every kernel with a wrong rating before it fails, and names only this one, so the ratings
  of this PR's kernels agree with their tables. It stops before it compares the recorded errors in `past_grid.json`:
  recorded again in a clean clone, the file differs in three lines only, `fa3_varlen_attention`,
  `fused_fp8_qkv_kv_cache` and `sparse_shared_kv_mqa_attention`, which are out of date on `main` in the same way.
- `just test-cpu 8`, Rust part: 2,317 passed, 108 ignored.
- `just test-cpu 8`, pytest part: all 7,712 collected tests ran, in two runs: 7,652 passed and 48 skipped in the
  first, which was stopped at a time limit with 12 not finished; those 12 passed in a second one. The host was short of
  memory, and NumPy's request for huge pages hung in the kernel; the second run set `NUMPY_MADVISE_HUGEPAGE=0`. Before
  the merge of the past-grid records, which changes no Python that these tests import, one run gave 7,664 passed and 48
  skipped.
- The presets tier (`pytest -m presets`, 12 workers): 307 passed, 1 skipped.
- **Deployment golden** `deepseek_v41_sglang_dspark`, the whole program in its three kinds of step: `fabric: pcie` and
  the approximate Engram table, every price from a row. The arch goldens of the other deployments do not change; in
  `tests/golden/` only the past-grid files do. Six small lookups of the one-request decode lie below the grid.
- **Past-grid record**, one kernel at a time: each table predicts its own outermost points, and the kernel says what its
  prices past the grid rest on. 84 configs of this deployment are added, for 37 pairs of kernel and backend; the 964
  older configs are all still there. The nine new kernels are rated: `HeldOut` where nine of ten predictions stay within
  a factor of 1.5 (`dense_indexer_select_decode`, `mhc_combine_rms_norm`, `mhc_mix_stats_sinkhorn`), `Rough` for the
  other six.
- **Three shared kernels go from `HeldOut` to `Rough`** because of their new backends on this GPU:

  | Kernel, backend | Within a factor of | Why |
  | --- | --- | --- |
  | `batched_gemm`, `sglang_grouped_o_proj_verify` | 3.17 above the grid, 2.73 below | SGLang changes the launch from 8 to 9 rows, and `torch.bmm` gets faster from 32 to 64 |
  | `embedding_row_gather`, `sglang_triton` | 2.09 above | The time per token grows 1.45 times from 8,192 to 12,288 tokens and doubles by 32,768 |
  | `single_gemm`, `sglang_triton_block32_fp8` | 3.04 below | One row takes longer than four |

  The rating is one word per kernel, so their other backends now read `Rough` too. The recorded errors of those backends
  did not change, and no price changes: the word is used by this test and in the text of a lookup warning.
- `cargo clippy` reports `never_loop` in `simulator/arch_selector/config.rs:47`. It is on `main` and not changed here.

### Simulation

`draft_presets/rtxpro6000_sglang_tp4_ep4_dspark.yaml` in a clean clone: 0 of 3,174 rows missing, exit code 0, all 100
requests of diverse_100 finished. Without the two Engram entries the run stops with exit code 1, "filling 36 missing
profile.db spec(s) needs a GPU".

| ms | p50 | p90 | p99 |
| --- | ---: | ---: | ---: |
| TTFT | 859.4 | 14,965.1 | 42,958.0 |
| TPOT (98 requests) | 64.8 | 170.1 | 16,346.3 |

3,204.6 tokens/s in all: 3,007.4 prompt and 197.3 output. These are predictions with an approximate Engram lookup,
borrowed draft routing and an assumed acceptance. The high p99 of TPOT comes from the policy and the arrivals, not
from a kernel: prefill goes first, so for about 45 s at the start requests with a first token wait, and the two slowest
have only 3 output tokens.

- **Kernel time**: decode index selection 35.9%, MoE 22.6%, FP8 and BF16 GEMMs 13.2%, all-reduce 12.2%, prefill index
  selection 6.2%, Engram lookup 1.0%.
- **Outside the grid**: the draft's window attention is held at its last context (256 tokens), which covers its window
  of 128. `rms_norm` below 32 rows and the window KV store below 8 rows take the edge or extend it; each is 2 to 3 us.
- **Gap analysis** of the 2,742 GPU-seconds: 30.6% at the hardware limit, 6.3% hardware gap, 38.7% kernel gap, 24.4%
  batching. `gpu/spec.json` has no tensor peak for this GPU, so compute kernels are held to the best measured rate
  at the hardware limit too, and the hardware gap covers memory only.
- **R6 and R7** need the dense BF16 peak. NVIDIA's Server Edition page gives "1 PFLOP" without saying whether it assumes
  sparsity. Its RTX PRO Blackwell architecture paper (v1.1, Table 4) gives 503.8 TFLOPS dense and 1,007.6 with sparsity,
  but for the Workstation Edition. So the field stays empty.
- **Draft routing.** Busiest rank over the mean, per draft layer: offset 0 (used) 1.22, 1.32, 1.26; offset 1 1.40, 1.48,
  1.38; offset 2 1.50, 1.20, 1.34. These are token counts. What they mean in time was not measured.

### Against PR #128's captures

History, not acceptance: the captures are of v0.5.23 with patches. Priced on 2026-12-30 with the `profile.db` of
9d1e7a171.

| ms per step | Case 07, `pcie`: capture | Ours | Case 20, P2P: capture | Ours |
| --- | ---: | ---: | ---: | ---: |
| Prefill, 2,048 tokens: comparable rows | 199.4 | 179.9 | 120.2 | 125.9 |
| of it all-reduce | 79.3 | 49.0 | 49.4 | 19 rows missing, not compared |
| of it MoE | 36.3 | 43.3 | 36.4 | 43.3 |
| of it FP8 GEMMs | 50.6 | 50.3 | 53.4 | 50.3 |
| Prefill: GPU busy | 204.0 | 184.8 | 177.3 | 61 rows missing, not compared |
| Decode, 16 requests: comparable rows | 67.6 | 57.2 | 55.8 | 46.3 |
| of it FP8 GEMMs | 20.1 | 11.3 | 20.8 | 11.3 |
| Decode: GPU busy | 56.9 | 72 rows missing, not compared | 55.8 | 133 rows missing, not compared |

- **Case 07, prefill, 9% less busy time**: the all-reduce of that host takes 30 ms more, and our MoE 7 ms more.
- **MoE** is not an error figure: the captures served other text, with other experts.
- **FP8 GEMMs.** At 2,048 rows seven shapes read 1.005 of the capture (1.003 to 1.011). In decode the capture's sum
  is nearly twice ours; the shared expert's GEMMs run beside the MoE there, and our rows are each kernel alone. The six
  shapes that overlap nothing read 0.86 of the capture, about 0.55 ms a step or 1% of the busy time. Our 112 rows lie
  between grid points at 64 and 128. The cause is open.
- **Window attention** (`paged_sparse_mla`), whole call with its page launches: 162.4 against about 137 us at 2,048 rows
  without compressed keys (1.19), 1.06 to 1.09 with them, 1.09 to 1.22 in decode. Together 0.36% of the busy time of a
  prefill and 0.34% of a decode step. The kernel's name and grid come from the source; the row's trace does not record
  them. The engine had FlashInfer 0.7.2, we have 0.7.3.
- **mHC post with combine and norm** at 2,048 rows: 112.5 against 86.4 us, 38 launches, +992 us or 0.51% of the busy time
  of a prefill step of case 21 (0.67% without communication). It is the same as before the 23 `mhc_post` rows were
  repeated, because `mhc_post_combine_rms_norm` has rows of its own. Partial chunks of 1,152 to 1,920 rows, one step
  each in that capture, reach 0.90 to 0.95% of the busy time of a full 2,048-token step.
- For both: the stand-alone timer flushes L2 before each measured call; the capture ran the kernels back to back, so
  reuse of cached data may explain part of the difference. Version and cache effects have not been separated.
- **Index selection at a context length of 1,048,576** (case 21, P2P), the largest part of the simulation: with the BF16
  GEMMs and small copies, which the capture cannot tell from it, 34.0 ms in the capture and 38.8 ms in ours for a decode
  step of 8 requests (+14%), and 35.7 against 36.6 ms for a prefill (+2%). The cause of the +14% is open.
- **Other ratios** at 2,048 rows: router 1.001, FP32-output GEMM 1.02, LM head 0.998. The new FP8 rows are above 2,048
  rows, where no capture exists.
- **Time without a kernel.** "Busy" counts every moment with at least one kernel once. The program prices kernels, not
  the gaps between them. In case 07 a decode step of 14 requests takes 57.2 ms from start to start, 1.6 ms (2.8%) of it
  with no kernel running; a 2,048-token prefill takes 225.3 ms, 18.6 ms (8.3%) of it without one. These include the
  profiler's own cost, and no price here contains them.
- **Requests** of case 07 are not compared: 72 rows missing. Measured there, after graph recording (48 requests): TTFT
  1,244 / 1,867 / 2,696 ms and TPOT 42.9 / 59.9 / 74.9 ms (p50 / p90 / p99). Case 20 has no clean requests.

### Launches

- **Launched kernels against v0.5.23**, 89 steps on one GPU of case `20_balanced_anchor_c16_p2p`, range per step:

  | | Decode, 63 steps | Prefill, 26 steps |
  | --- | ---: | ---: |
  | Launched | 2405–2423 | 2636–3281 |
  | Matched | 1830 | 1640–1642 |
  | Optional | 146 | 208–226 |
  | Undecided | 0 | 0–34 |
  | Not matched: listed, not launched | 0 | 1 |
  | Not matched: launched beyond the listing | 0 | 0 |
  | Not matched: launched, not listed | 429–447 | 770–1397 |

  So the two do not agree launch for launch. Nearly all unlisted launches are torch's index and copy kernels; the
  decode step also has nine broadcasts that 9d547e19 no longer makes. Their share of the summed kernel time is 1.72 to
  1.74% in decode and 2.17% in prefill (median). It is not an end-to-end error. Undecided are
  GEMMs and top-ks of the index selection, on steps with several streams. The one listed kernel that is missing is a
  cast of the last logits, which v0.5.23 runs with torch. No capture of 9d547e19 exists.
- **Launch order** is compared only for iteration 6, the one step on a single stream. The other 88 run on 16 or 42
  streams, where no global order is compared. Iteration 6 has 50 neighbours in another order. None breaks a
  dependency, and none changes the price: a prefill runs on one stream, so its price is the sum of its kernels.

  | Count | What the engine does | Why ours differs |
  | ---: | --- | --- |
  | 40 | `wq_b` and its RoPE, then the window KV store | Both versions do this (`_forward_prepare`). The two read separate halves of the `wqkv_a` output, and attention waits for both. We list the store first |
  | 8 | The index query's RoPE and FP4 rounding, then the head weights, then the scores | Both versions do this (`prefill_requests`). We measure rounding, scores and top-k as one `select` row, and list it after the head weights that its scores need. Nothing is priced twice |
  | 2 | mHC post, stream mean, combine with norm | v0.5.23 launches post and combine apart, with the mean between them; 9d547e19 fuses them. The mean at the entry of layers 37 and 38 is there, but the tool pairs it with the next layer's |

- **What is left out.** Iteration 7 is the first step whose tail layers run from CUDA graphs, and the server records
  them in it: 32 extra passes of layers 20 to 39, 48,446 launches against about 3,200. The other captures of PR #128
  are not counted: `01_decode_graph_sizes_c16` and `21_decode_midbatch_ctx1m_c8_p2p` ran with other context lengths
  (8,192 and 1,048,576 against 16,384), and `07_balanced_anchor_c16` is the same workload on the other host.
- **Other models** (GLM-5.3-Flash, DeepSeek-V4.1 on vLLM, Qwen3.8-27B on H100 and H200; 22 steps): the changed tool
  loses no difference that `main` reports.

## Not finished

- One of the two real Engram deployments, `pcie_p2p`, the draft routing's sensitivity and the context length of the
  captures: rows are missing, see [What can be used](#what-can-be-used).
- An alignment with a real server of 9d547e19.

## Dependencies

- `UW-SyFI/servingstudio-workload` on Hugging Face, for the target's captured tokens.
- Publishing needs one of the two real Engram deployments above.

## Contribution licensing

Builds on PR #128 by Yile Gu, who is co-author of the commits that use it.

- [ ] I have read the project's CLA.
- [ ] I have the right to submit this contribution.
- [ ] I have disclosed any third-party code or licensing restrictions.
