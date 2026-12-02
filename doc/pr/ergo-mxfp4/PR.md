# feat(ergo): Amazon Ergo MXFP4 on vLLM (DSpark k=8, TP/DP/EP, PP8, 1M B200 DB)

## Purpose

Model Amazon Ergo MXFP4 (`Amazon-FMR/Ergo`: 64 layers — 1 dense + 63 MoE with
top-8 of 256 non-gated ReLU^2 MXFP4 experts, hybrid 3:1 sliding-window-512 /
global-NoPE GQA 64Q/8KV, sequence-parallel fused AG/GEMM and GEMM+RS, sandwich
gated residual RMSNorm) as vLLM (`vllm/vllm-openai:amazon-fmr-ergo`, commit
`7fd7b0f938`) serves it on HGX B200 NVL8 across TP/DP/EP (`TP8/EP8`,
`TP4xDP2/EP8`, `TP2xDP4/EP8`, `TP1xDP8/EP8`, with and without DSpark k=8) and
pipeline-parallel (`PP8`, `TP=1/EP=1`) deployments up to 1M context. Checks
the primary `TP8/EP8` + DSpark k=8 deployment (`chunk=8192`,
`FULL_AND_PIECEWISE` CUDA graphs) against a live vLLM capture of
`trace/diverse_100.csv`.

What it adds:

- **Archs and worklets.**
  - `ergo_vllm_mxfp4_tp_attn_ep_moe_dspark` and non-spec
    `ergo_vllm_mxfp4_tp_attn_ep_moe`
    (`simulator/src/arch/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark.rs`, 85 CostTree
    leaves on DSpark k=8), supporting `dp_size >= 1` (`TP8/EP8`, `TP4xDP2/EP8`,
    `TP2xDP4/EP8`, `TP1xDP8/EP8`) across `unified` and `pd` deployments.
  - `ergo_vllm_mxfp4_pp` (`simulator/src/arch/ergo_vllm_mxfp4_pp.rs`), 8-stage
    pipeline-parallel (`PP8`, `TP=1/EP=1`, `deployment: pp`), splitting 64
    layers uniformly into 8 layers/stage (2 global NoPE + 6 SWA-512 per stage).
  - L3 worklets (`ergo_attn_tp.rs`, `ergo_dense_mlp_tp.rs`,
    `ergo_mega_moe_ep.rs`), covering:
    - reconciled Pool 0 hybrid KV cache layout matching `--kv-cache-dtype fp8`
      + `--kv-cache-dtype-skip-layers sliding_window` (48 SWA-512 layers in
      BF16, 16 global NoPE layers in FP8, plus 5 DSpark draft SWA-32768 layers
      in BF16; 50.00 GiB/GPU Pool 0 -> `56.39x` @ 131K vs live vLLM `56.34x`)
      and exact per-GPU weight footprint (88.40 GiB/GPU with TP-sharded
      `markov_w2` weights);
    - `contract::split_short_appends` (`runs_as_decode`) across all three Ergo
      archs so 1-token cached-prefix appends route through `attn_decode` rather
      than `attn_prefill` (matching vLLM `flashinfer.py:1990-1998`);
    - SP row-threshold switches (`VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS=2048`
      for `fused_ag_gemm`, `VLLM_ENABLE_GEMM_RS=1` at `M >= 1024` for
      `cute_gemm_rs`, and `mnnvl_lamport` SP all-gather / reduce-scatter
      fallback);
    - `flashinfer_balanced_decode` split-request global decode modeling and
      TRT-LLM-gen BF16/FP8 SWA/global paged attention (with SWA-512 prefix
      clamp and zero-extrapolation 1M context grids);
    - DSpark k=8 draft proposer (`FLASH_ATTN` rect/FA4 up to 64K, Markov head)
      and `torch_vllm` batch-sharded sampling.
- **L1 kernels (4 new kinds + 2 extended kinds).**
  - `mega_moe_relu2_postnorm`: Ergo's fused SM100 DeepGEMM MegaMoE kernel
    (dispatch + MXFP4 up-proj + ReLU^2 + MXFP4 down-proj + combine + fused
    post-norm).
  - `fused_ag_gemm`: SymmMem fused all-gather + GEMM (`vllm_symm_mem`) with
    CUDA-graph capture and GPU-side rank synchronization.
  - `cute_gemm_rs`: CuTe-DSL fused GEMM + reduce-scatter (`vllm_cutedsl`) with
    CUDA-graph capture and GPU-side rank synchronization.
  - `sandwich_gated_residual_rms_norm`: fused sandwich gated residual RMSNorm
    (`_residual_norm_kernel`, `vllm_triton`).
  - `paged_attn_batch_decode` & `paged_attn_batch_prefill`: optional
    `sliding_window` and `q_len` (speculative verify `q_len = 9`) parameters
    plus BF16 KV support (`trtllm_gen`). Absent values stay `NULL` and are
    excluded from existing identities/hashes.
- **Model work and alignment pack.**
  - `model/config/ergo_mxfp4.json`, `model/config/ergo_dspark.json`,
    `model/work/models/ergo.py` (2-matrix non-gated ReLU^2 MXFP4),
    `model/work/location_maps/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark.json`
    (all 85 leaves), and `alignment/nsys/evidence.py` label extraction.
  - Alignment pack `presets/alignment/ergo_mxfp4_b200_tp8_ep8/` with
    95 nsys label rules (`label_rules/make_rules.py`, `rules.json`,
    `manifest.json`; 0 subsumptions, 0 conflicts) and measured decode
    (`1.0145`) / piecewise-prefill (`1.0542`) GPU duty-cycle multipliers.
- **Supporting fixes.**
  - `simulator/src/timing/kernels/elementwise.rs`: `MAX_ELEMENTWISE_TOTAL_BYTES`
    (128 GiB) `infeasible_mask` guard so infeasible 160 GiB single-GPU sweep
    cells fail as infeasible instead of OOMing during profiling.
  - `profiling/container/enroot_build.py`: unlink `/etc/rc` after `enroot create`
    so OCI images with a baked `ENTRYPOINT` execute `/bin/sh` cleanly during
    enroot image builds.
  - `tests/test_profile_container.py` & `tests/test_alignment_campaign.py`:
    register the two new fabric-memory backends (`cute_gemm_rs`,
    `fused_ag_gemm`) and Ergo's k=8 captured spec counters.
- **Public presets (`presets/public/Ergo/`, `presets/public_sim/Ergo/`, catalog entries).**
  Pending confirmation to upload the staged `diverse_100` capture
  (`ergo_mxfp4/vllm_dspark_k8/diverse_100/capture/20261202/`) to
  `UW-SyFI/servingstudio-workload` so the public preset can pin its 40-hex
  Hugging Face commit SHA (`just test-presets`).

[`README.md`](README.md) has the modeling notes, the evidence and the known gaps.

## Test Plan

- **Alignment Phase 1** for `ergo_mxfp4_b200_tp8_ep8`, per
  `operate-run-alignment` at `AP=1`: Check 1 (kernel), Check 2 (duty cycle),
  and Check 3 (E2E) on `trace/diverse_100.csv`. Tables come from
  `alignment-campaign compare --markdown`.
- **Unit tests** for `ergo_vllm_mxfp4_tp_attn_ep_moe_dspark`, `elementwise`,
  `model/work/models/ergo.py`, all 4 new L1 kernels, and the
  `paged_attn_batch_{decode,prefill}` extensions.
- **Full CPU gate** (`cargo test -p simulator --lib` and
  `pytest -m "not gpu and not agent and not bench and not presets"`).
- **Dry-run DB coverage check** (`simulator timing-predict --dry-run`) against
  shipped `profiling/profile_db/`.
- **Pack check** (`alignment-campaign check --pack ergo_mxfp4_b200_tp8_ep8`).

Not run: `just test-gpu`, `just test-bench`, `just test-agent`, and
`just test-presets` (Ergo public presets await the `servingstudio-workload`
capture commit SHA).

## Test Result

- **Full CPU gate.**
  - `cargo test -p simulator --lib`: **1,959 passed, 0 failed, 9 ignored**.
  - `pytest -m "not gpu and not agent and not bench and not presets"`:
    **6,219 passed, 0 failed** (with `test_pack_check_reports_no_errors[ergo_mxfp4_b200_tp8_ep8]`
    passing where the staged local `logs/.../token_corpus/manifest.json` is
    present, pending upload to `UW-SyFI/servingstudio-workload` and URI repin).
- **Pack validation.** `alignment-campaign check --pack ergo_mxfp4_b200_tp8_ep8`:
  **1 case(s), 1 variant(s): 0 error(s), 0 warning(s)** (with local corpus).
- **DB coverage (`timing-predict --dry-run`).**
  - `TP8/EP8` alignment pack: `0 / 6393 specs missing across 83 kernels`.
  - Extended TP/DP/EP, non-spec `k=0`, `PP8`, and 1M-context zero-extrapolation
    grids: 14/16 configs at **0 missing** (remaining 4 cells on `tp1_dp8_dspark`
    `flashinfer_attn_rect` at `num_requests=256, kv_len=65536` are hardware OOM
    infeasible).
- **Alignment Phase 1 (`diverse_100`).** Pasted unchanged from
  [`alignment_phase1.md`](alignment_phase1.md) (`alignment-campaign compare
  --markdown`), backed by [`metrics_phase1.json`](metrics_phase1.json):

| Case | kernel_abs_pct | kernel_signed_pct | map_coverage_pct | e2e_mean_pct | output_tps_pct | server_tpot_mean_pct | server_ttft_mean_pct |
|---|---:|---:|---:|---:|---:|---:|---:|
| tp8_ep8_c8192_s64/01_tp8_ep8_diverse_100 | +4.75% | -0.25% | 97.29% | -1.59% | +0.02% | -3.94% | -12.98% |

Additional `metrics_phase1.json` checks:
- `gpu_time_multiplier`: **1.0229** overall (`1.0145` on FULL-graph decode,
  `1.0542` on PIECEWISE-graph mixed/prefill), PASS (`< 1.5`).
- `iteration_cycle_mean_pct`: **-0.02%** (`21.918 vs 21.914 ms`), PASS (`< 8%`).
- `iterations_pct`: **+0.00%** (`6,056 vs 6,056`), PASS (`< 1%`).
- `prefill_tokens_mean_pct`: **+0.00%** (`340.44 vs 340.44`), PASS (`< 1%`).
- `decode_batch_mean_pct`: **+0.21%** (`4.837 vs 4.847`), PASS (`< 1%`).
- `measured_critical_path_fraction`: **99.02%** (`57,047.3 / 57,614.1 ms`).
- Out of tolerance: `scheduled_kv_mean_pct = -1.58%` (tol 1%) and
  `server_ttft_mean_pct = -12.98%` (tol 12%) — causes below.

Check 1 by batch bucket (from `alignment_iteration_report.json`, 2,754 paired
iterations; signed error is `(sim - meas) / meas`):

| Bucket | n | Measured (ms) | Simulated (ms) | Signed | Abs |
|---|---:|---:|---:|---:|---:|
| decode, 1 request | 706 | 12.83 | 14.05 | +9.53% | 9.53% |
| decode, 2 | 302 | 14.20 | 14.83 | +4.45% | 4.45% |
| decode, 3-4 | 508 | 15.81 | 16.10 | +1.82% | 1.98% |
| decode, 5-8 | 974 | 18.92 | 18.57 | -1.85% | 2.04% |
| decode, 9-16 | 125 | 20.72 | 21.29 | +2.76% | 2.78% |
| decode, all | 2615 | 16.21 | 16.57 | +2.19% | 3.92% |
| mixed, cut chunk (>=8000 tok) | 110 | 123.31 | 114.59 | -7.07% | 7.07% |
| mixed, partial chunk (<8000 tok) | 29 | 56.90 | 52.95 | -6.94% | 7.09% |
| mixed, all | 139 | 109.45 | 101.73 | -7.05% | 7.07% |
| all | 2754 | 20.92 | 20.87 | -0.25% | 4.75% |

Alignment Phase 2 has not been run.

### Known gaps

Each gap is detailed in [`README.md`](README.md#known-gaps).

- **Prefill / mixed steps are 7.05% fast (`server_ttft_mean_pct = -12.98%`,
  0.98% past the 12% tolerance).** `attn.prefill` peak matches within 0.02%
  (54.21 vs 54.22 ms), while on `T=8192` prefill chunks `mega_moe.fused` p99 is
  59.57 ms measured vs 53.16 ms simulated (-6.4 ms, ~101 us/layer across 63 MoE
  layers from cross-rank NVSHMEM tail skew and live L2/thermal state), plus
  -1.5 ms across `attn.qk_norm_rope` and `mega_moe.topk`. Under the 10-request
  burst queueing depth, this compounds to -90 ms mean TTFT (693.5 vs 603.5 ms).
- **`scheduled_kv_mean_pct = -1.58%` (0.58% past the 1% tolerance).** Total
  iterations (+0.00%), mean prefill tokens (+0.00%), and mean decode batch
  (+0.21%) match; the -1.58% shift comes from stochastic variance in per-request
  completion order under independent `speculative_acceptance_by_output_position`
  draws across the 100-request run.
- **Decode bs=1 is +9.53% slow (12.83 vs 14.05 ms).** Driven by slightly
  pessimistic isolated microbenchmark timings on `mega_moe.fused` (+6.10% decode)
  and `attn.wqkv_gemm` / `mega_moe.router` at `M = 9` tokens.
- **`reference_engines/vllm/` is left unchanged at `origin/main` (`c5db9bd`).**
  `vllm/vllm-openai:amazon-fmr-ergo` (`7fd7b0f938`, CUDA 13.0) is a release
  branch image that does not include upstream `c5db9bd` models (e.g. Kimi-K3.1),
  so this PR does not overwrite the shared `reference_engines/vllm/BASE.yaml`.

### Changes that reach other models

- `paged_attn_batch_decode` and `paged_attn_batch_prefill`: add optional
  `sliding_window` and `q_len` fields (`None` by default, stored as `NULL` and
  excluded from existing config identities and `args_hash`), plus BF16 KV
  support. Existing rows and other archs' predictions are unchanged.
- `flashinfer_attn_rect` / `fa4_block_rect`: add BF16 support; existing FP8
  identities and rows are unchanged.
- `simulator/src/timing/kernels/elementwise.rs`: add `infeasible_mask` for
  specs whose single-GPU `input + output` buffer exceeds 128 GiB
  (`MAX_ELEMENTWISE_TOTAL_BYTES`). Feasible specs are unaffected.
- `profiling/container/enroot_build.py`: unlink `/etc/rc` on `enroot create`
  so OCI images with a baked `ENTRYPOINT` honor `ENTRYPOINT []`.
- `profiling/profile_db/`: 19 kind files change (15 existing + 4 new), adding
  32,415 `NVIDIA B200` rows only (0 conflicts, 0 modified `main` rows). The
  other 132 kind files are untouched.

## Dependencies

- **Token corpus and acceptance (staged for upload):** prepared under
  `ergo_mxfp4/vllm_dspark_k8/diverse_100/capture/20261202/`
  (`manifest.json`, `routes.u16`, `trace.csv`, `provenance.json`) for
  `UW-SyFI/servingstudio-workload`. `presets/alignment/ergo_mxfp4_b200_tp8_ep8/campaign.yaml`
  will be repinned to the `hf://datasets/UW-SyFI/servingstudio-workload@<sha>/...`
  URI once uploaded.
- **vLLM capture image:** `vllm/vllm-openai:amazon-fmr-ergo`
  (`sha256:ff45b54f0a0b04ff40c4d7f114dffe4110003767d275907331e310dab360ed37`,
  commit `7fd7b0f9381ec3f4582b0e756eeffe720b6ce6be`).
- **`profiling/profile_db/`** gains **32,415** `NVIDIA B200` kernel rows in 19
  kind files (4 new: `cute_gemm_rs.db`, `fused_ag_gemm.db`,
  `mega_moe_relu2_postnorm.db`, `sandwich_gated_residual_rms_norm.db`), merged
  row-wise onto `origin/main` with `kernel-profile merge-db` (0 conflicts,
  every `main` row unchanged). Directory grows from 116.3 MiB to 123.9 MiB:

  | Kind file | Rows added | Size on `main` (KiB) | Size with this PR (KiB) |
  |---|---:|---:|---:|
  | `all_reduce_fusion.db` | 85 | 96 | 108 |
  | `cute_gemm_rs.db` | 90 | new file | 44 |
  | `elementwise.db` | 830 | 1,884 | 1,992 |
  | `fa4_varlen_attention.db` | 497 | 1,064 | 1,524 |
  | `flashinfer_attn_rect.db` | 1,916 | 928 | 1,264 |
  | `fused_ag_gemm.db` | 81 | new file | 44 |
  | `gemm_fp32_output.db` | 135 | 276 | 296 |
  | `kv_cache_append.db` | 980 | 224 | 376 |
  | `mega_moe_relu2_postnorm.db` | 173 | new file | 248 |
  | `moe_ep_reduce_scatter.db` | 66 | 92 | 104 |
  | `moe_fused_topk.db` | 41 | 40 | 44 |
  | `paged_attn_batch_decode.db` | 16,040 | 168 | 3,272 |
  | `paged_attn_batch_prefill.db` | 9,456 | 364 | 3,216 |
  | `residual_rms_norm.db` | 68 | 84 | 100 |
  | `rms_norm.db` | 68 | 228 | 240 |
  | `row_all_gather.db` | 66 | 64 | 76 |
  | `sandwich_gated_residual_rms_norm.db` | 68 | new file | 40 |
  | `silu_and_mul.db` | 272 | 108 | 144 |
  | `single_gemm.db` | 1,483 | 3,428 | 3,684 |

## Contribution licensing

- [ ] I have read the project's CLA.
- [ ] I have the right to submit this contribution.
- [ ] I have disclosed any third-party code or licensing restrictions.
- [ ] I understand that CLA acceptance must be recorded before this
      contribution can be merged.

Third-party material included or adapted here: none.

---
<details>
<summary>Checklist</summary>

- [x] **Doc-backed — name the file.** Follows `doc/detailed_design/L1.md`–`L4.md`,
  `doc/detailed_design/kv_cache_groups.md`, `skills/top-add-new-arch/SKILL.md`,
  and `skills/dev-finalize-model-addition/SKILL.md`.
- [x] **Formatting radius matches the change.** `git status --short` is clean;
  newly added `.rs` files were formatted with
  `rustfmt --edition 2021 --config skip_children=true <file.rs>` and untouched
  existing lines were not reformatted.
- [x] **`profiling/profile_db/`:** 15 existing kind files merged row-wise via
  `kernel-profile merge-db` (0 conflicts, 0 modified `main` rows) + 4 new kind
  files added; 32,415 rows total, all measured on `NVIDIA B200` (HGX B200 NVL8).
- [x] **Unmeasured shapes still fail.** All 4 new kinds and 2 extended kinds
  preserve strict cache identity; unmeasured shapes/backends/TP/EP fail rather
  than borrowing neighbors.
- ~~**Goldens.** n/a, no existing throughput/sim-speed goldens modified.~~

</details>
