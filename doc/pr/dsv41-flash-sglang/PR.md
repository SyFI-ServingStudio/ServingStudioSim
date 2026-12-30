# feat: DeepSeek-V4.1-Flash with DSpark on SGLang, four RTX PRO 6000

## Purpose

Port of Yile Gu's original implementation (PR #128) to the program structure that `main` has now: SGLang serves
DeepSeek-V4.1-Flash on four RTX PRO 6000 (TP4 attention, EP4 experts, DSpark with 6 draft tokens, 16 requests). The
program follows SGLang 9d547e19 with this repository's patches. The original's captures and findings are used here.

What it adds:

- **Arch** `deepseek_v41_sglang_dspark`, with its verify, draft and prefill programs. It takes greedy requests only,
  and its worker never mixes prefill and decode in one step.
- **Kernels**: nine new kinds and the SGLang backends of the kinds that existed, among them the SM120 CUTLASS MoE.
- **Work labels**: the location map `deepseek_v41_sglang`, for R6 and R7.
- **`alignment.kernel_order`**: each launch now counts for at most one listed kernel, and what the capture cannot
  decide is reported as undecided.
- **Draft presets**, not published ([`draft_presets/README.md`](draft_presets/README.md)), and
  [`compare_with_v0523.py`](compare_with_v0523.py), which puts our prices beside PR #128's captures.

## What this does not support

- **The Engram lookup is an approximation.** The only priced deployment names it in its backend map:
  `sglang_triton_anonymous_table`, one GPU on its own process's huge pages. The engine's shared table for four ranks
  is not priced unless a four-card host with huge pages in shared memory measures it. The approximation is not
  registered for public use, and no format gets a new field for it.
- **4 KiB pages are not priced.** PR #128's peer-to-peer host (RunPod) is such a host: `shmem_enabled` is `never`, and
  its server log says that 0% of the table is in huge pages.
- **The fabrics are not equally checked.** For `pcie` (Massed Compute) PR #128 has kernels and clean requests of one
  host. For `pcie_p2p` (RunPod) it has kernels only. Both are of v0.5.23, so they are history, not acceptance.
- **Borrowed or assumed inputs**: the draft's expert routing, and on diverse_100 the acceptance. The draft presets'
  README says which numbers are measured.

## Test Plan

- `just test-cpu 8`
- `just test-presets 8`
- `python -m alignment.kernel_order` on PR #128's peer-to-peer capture, and on the captures of three other models
- `python -m launcher draft_presets/rtxpro6000_sglang_tp4_ep4_dspark.yaml --dry-run`

Not run: a simulation or prediction of this deployment. Its `profile.db` rows are not merged yet, and a missing row
is an error.

## Test Result

- CPU and preset tests: `just test-cpu 8`: pytest 7654 passed, 48 skipped, Rust tests pass. `just test-presets 8`: 307 passed, 1 skipped.
  The arch golden of this deployment is missing until its rows are merged.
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

## Dependencies

- The `profile.db` rows of this deployment: single-GPU kernels on one card, collectives on four.
- The arch golden, recorded after those rows are merged.

## Contribution licensing

Builds on PR #128 by Yile Gu, who is co-author of the commits that use it.

- [ ] I have read the project's CLA.
- [ ] I have the right to submit this contribution.
- [ ] I have disclosed any third-party code or licensing restrictions.
