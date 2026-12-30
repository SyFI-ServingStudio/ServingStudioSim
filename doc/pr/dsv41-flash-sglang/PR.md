# feat: DeepSeek-V4.1-Flash with DSpark on SGLang, four RTX PRO 6000

## Purpose

Adds the deployment of PR #128 to the program structure that `main` has now: SGLang serves DeepSeek-V4.1-Flash
on four RTX PRO 6000 (TP4 attention, EP4 experts, DSpark with 6 draft tokens, 16 requests). The program follows
SGLang 9d547e19 with this repository's patches. This replaces PR #128, which was written against the earlier
structure; its captures and findings are used here.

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

- CPU and preset tests: `just test-cpu 8`: pytest 7653 passed, 48 skipped, Rust tests pass. `just test-presets 8`: 307 passed, 1 skipped.
  The arch golden of this deployment is missing until its rows are merged.
- **Launched kernels against v0.5.23**, 89 steps on one GPU, range per step:

  | | Decode, 63 steps | Prefill, 26 steps |
  | --- | ---: | ---: |
  | Launched | 2405–2423 | 2636–3281 |
  | Matched | 1830 | 1640–1642 |
  | Optional | 146 | 208–226 |
  | Undecided | 0 | 0–34 |
  | Not matched: listed, not launched | 0 | 1 |
  | Not matched: launched beyond the listing | 0 | 0 |
  | Not matched: launched, not listed | 429–447 | 770–1397 |

  So the two do not agree launch for launch. Nearly all unlisted launches are torch's index and copy kernels, about 2%
  of the summed kernel time; the decode step also has nine broadcasts that 9d547e19 no longer makes. Undecided are
  GEMMs and top-ks of the index selection, on steps with several streams. The one listed kernel that is missing is a
  cast of the last logits, which v0.5.23 runs with torch. No capture of 9d547e19 exists.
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
