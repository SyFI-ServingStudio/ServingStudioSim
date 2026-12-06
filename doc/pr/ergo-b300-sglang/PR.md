# feat(ergo): Amazon Ergo MXFP4 on B300 under vLLM and SGLang (DSpark, TP8 + EP8)

## Purpose

Extend the Ergo MXFP4 model (#147: vLLM on B200) to HGX B300 NVL8, and add SGLang as a
second serving engine. Both are checked against B300 captures of `trace/diverse_100.csv`.

- **vLLM on B300.**
  - New engine variant `reference_engines/vllm-ergo` on the Ergo image
    `vllm/vllm-openai:amazon-fmr-ergo`. 0001 (`image:`) is the image's own vLLM source
    over the nearest public main commit `bafe5cc`; it is reverse-checked, not applied.
    0002 is the alignment patch line, moved onto that source.
  - `reference_engines/vllm` stays at main's base (`c5db9bd`) unchanged.
  - Both Ergo vLLM packs (B200 and B300) select the variant with
    `reference_engine: vllm-ergo`. It serves `vllm_ergo_env`; the one backend that needs
    `vllm.models.ergo` (`sandwich_gated_residual_rms_norm/vllm_triton`) runs there.
  - Profiler and runner: multi-window nsys capture, capture-only mode, the SGLang admin
    key, vllm-rs spec-decode counters, and `sglang_text` speculative lowering.
  - `alignment-campaign`: opt-in `speculative_acceptance_per_request`.
  - Speculative worker: `max_num_seqs` (vLLM `--max-num-seqs`).
  - Pack `presets/alignment/ergo_mxfp4_b300_tp8_ep8`.
- **SGLang on B300.**
  - Arch `ergo_sglang_mxfp4_tp_attn_ep_moe_dspark`, as the SGLang nsys capture shows it:
    TP attention over every token, FP8 KV on every layer, TP shared expert, MegaMoE EP8 on
    each rank's `ceil(T/8)` slice, and the DSpark block proposer.
  - SGLang-environment kernel backends: `sglang_torch_linear`, `torch_sglang`,
    `sglang_trtllm_gen` and `_kv_splits32` attention, `sglang_tp` all-reduce and
    all-gather, `sglang_deepgemm` MegaMoE.
  - Reference engine `reference_engines/sglang-ergo`. A pack selects it with
    `reference_engine: sglang-ergo`.
  - Pack `presets/alignment/ergo_mxfp4_b300_sglang_tp8_ep8`. No public preset: a public
    workload row needs a routing capture of this model (checkpoint + engine + proposer) on
    the hub, and the Ergo SGLang build cannot export expert routes.
- **SGLang scheduler options.** All opt-in; with defaults they leave every existing preset
  unchanged.
  - `prefill_decode_interval` + `_min_bs` (SGLang `--prefill-decode-interval`).
  - `--max-running-requests` maps to the existing `max_num_seqs`: in the simulator both
    cap the requests running per partition.
- **Frontend.**
  - `dependency` trace tag for spawn/join replay (req-frontend `ebe41ac`).
  - AIPerf idle caps `tree_idle_cap_s` / `system_idle_cap_s`. A cap applies only while
    nothing in the tree, or nothing at all, is in flight.
- **profile_db.** 7,504 vLLM and 21,427 SGLang B300 rows, merged into main's DB with
  0 conflicts.

[`README.md`](README.md) has the modeling notes, the evidence and the known gaps.

## Test Plan

```bash
just test-cpu
just test-presets
```

Also run:

- **vLLM byte regression.** Three Ergo vLLM presets (diverse_100 mix, diverse_100
  separate-prefill-priority, session c64). Every raw parquet is byte-compared between this
  branch and the vLLM-only commit 7adb5a02 with the same profile DB. A second comparison
  is against `ergo-align@2d75ac3f`.
- **Alignment Phase 1**, both packs, from the 2026-12-02 captures:
  `alignment-campaign check | render | run --phase timing_predict | label |
  run --phase analysis_kernel | simulation | analysis_e2e | extract | compare`, with
  `--alignment-phase 1`.
- **`reference_engines/sglang-ergo` image build** on cayenne
  (`just ref build-image sglang-ergo`): the patch applies and the
  `sglang_ergo_env` selfcheck imports.

Not run: the GPU tier (`just test-gpu`), `just test-bench`, and alignment Phase 2.

## Test Result

- `just test-cpu`: simulator lib 1989 passed, 9 ignored; pytest 6542 passed, 42 skipped.
- `just test-presets`: 9 passed, 1 skipped.
- **vLLM byte regression vs 7adb5a02:** 13 of 13 parquets identical. The SGLang, frontend
  and DB additions change nothing for vLLM.
- **vLLM vs `ergo-align@2d75ac3f`:** every parquet differs, by at most 1.4%:

  | Preset | TTFT mean ms (2d75ac3f → branch) | TPOT mean ms | finish time ms |
  |---|---|---|---|
  | diverse_100 mix | 512.54 → 512.50 | 7.20 → 7.19 | 69258.6 → 69309.8 |
  | diverse_100 separate-prefill-priority | 491.42 → 494.10 | 9.05 → 9.10 | 69714.3 → 69766.6 |
  | session c64 | 699.19 → 692.31 | 12.02 → 11.99 | 145604.8 → 145472.5 |

  The drift is already present at 7adb5a02, so it comes from origin/main moving
  (d6e0c138 → 54c203a7), from the ergo-align commits after 2d75ac3f, or from the DB. It
  was not bisected.
- **`vllm-ergo` image build** (cayenne, `vibesim-profiler-vllm-ergo:cd0f646fcf46e651`):
  - patch 0001 reverse-checks against the image;
  - 0002 applies;
  - the `vllm_ergo_env` selfcheck loads its runner;
  - in the image, `vllm.v1.worker.alignment_trace`, `vllm.models.ergo.ops` and the
    sandwich-norm runner import.
- **vLLM Phase 1 is not rerun after the split.** Re-rendering the B300 vLLM pack changes
  only its three capture configs, each gaining `reference_engine: vllm-ergo`.
  `timing_predict.yaml`, `analyze_*.yaml` and `trace.csv` are byte-identical, so the
  simulation inputs are unchanged.
- **`sglang-ergo` image build** (cayenne, `vibesim-profiler-sglang-ergo:e9eca433c59910e6`):
  - patch 0001 applies to the image's checkout;
  - the `sglang_ergo_env` selfcheck loads its runner;
  - in the image, `sglang.srt.observability.vibesim_alignment`, `deep_gemm.mega` and the
    SGLang runners import.

  Nothing was run on a GPU. The image's checkout is a private build, `64f2f82a2c` plus
  edits (README, Modeling choices).

### Alignment Phase 1, vLLM B300 (`ergo_mxfp4_b300_tp8_ep8`)

From [`alignment_phase1_vllm.md`](alignment_phase1_vllm.md)
([`metrics_phase1_vllm.json`](metrics_phase1_vllm.json)):

| Case | kernel_abs_pct | kernel_signed_pct | map_coverage_pct | e2e_mean_pct | output_tps_pct | server_tpot_mean_pct | server_ttft_mean_pct |
|---|---:|---:|---:|---:|---:|---:|---:|
| tp8_ep8_c8192_s64/01_tp8_ep8_diverse_100 | +3.60% | -1.12% | 97.33% | -0.87% | +1.42% | -5.88% | -11.34% |

Check 1 by stage, from `analysis_kernel/reports/alignment_iteration_report.json`:
decode signed +0.51% (5,350 iterations), mixed -6.05% (301); recommended
`gpu_time_multiplier` 1.0224.

E2E, from `analysis_e2e/reports/alignment_e2e_report.json`, simulated vs measured:

| | mean | p50 | p90 |
|---|---|---|---|
| server TTFT ms | 547.7 vs 617.8 | 222.1 vs 278.9 | 1754.7 vs 1927.6 |
| server TPOT ms | 9.7 vs 10.3 | 7.0 vs 7.7 | 16.1 vs 19.3 |
| E2E ms | 7182.4 vs 7245.4 | 2497.2 vs 2725.6 | 23231.0 vs 20540.8 |
| completion tok/s | 1025.3 vs 1010.9 | | |

### Alignment Phase 1, SGLang B300 (`ergo_mxfp4_b300_sglang_tp8_ep8`)

From [`alignment_phase1_sglang.md`](alignment_phase1_sglang.md)
([`metrics_phase1_sglang.json`](metrics_phase1_sglang.json)):

| Case | kernel_abs_pct | kernel_signed_pct | map_coverage_pct | e2e_mean_pct | output_tps_pct | server_tpot_mean_pct | server_ttft_mean_pct |
|---|---:|---:|---:|---:|---:|---:|---:|
| tp8_ep8_c16384_s64_sglang/01_tp8_ep8_diverse_100 | +2.41% | -0.36% | 97.27% | -2.13% | +3.01% | +101.76% | +2.70% |

Check 1 by stage: decode signed -1.68% (4,841 iterations), mixed +2.03% (173);
recommended `gpu_time_multiplier` 1.0073 (the pack applies none).

E2E, simulated vs measured:

| | mean | p50 | p90 |
|---|---|---|---|
| server TTFT ms | 1199.7 vs 1168.2 | 591.3 vs 555.8 | 3401.8 vs 3265.8 |
| server TPOT ms | 31.6 vs 15.6 | 8.5 vs 9.4 | 27.4 vs 28.4 |
| E2E ms | 9808.5 vs 10021.9 | 4957.9 vs 5107.7 | 28555.3 vs 27831.4 |
| completion tok/s | 1021.5 vs 991.6 | | |

### Out of tolerance (causes in the README)

| Pack | Metric | Value | Tolerance | Cause |
|---|---|---:|---:|---|
| SGLang | server_tpot_mean_pct | +101.76% | 11 | One request (33, 3 tokens): a 360 ms TTFT error lands its first token after a 122,879-token prompt arrives; prefill priority then holds its decode 3.0 s. Without it: +4.6%. |
| SGLang | iterations / decode batch / prefill tokens / scheduled KV | -4.51 / +4.53 / +4.72 / +8.08% | 1 | Same totals (2.062 M prefill tokens, 28,935 vs 28,987 request-rounds) packed into fewer iterations by a 3% faster sim. |
| vLLM | iterations / decode batch / prefill tokens / scheduled KV | -2.80 / +2.89 / +2.89 / +9.22% | 1 | Same pattern at +1.4% throughput (as on ergo-align: -1.94 / +1.98 / +1.98 / +8.25%). |

Alignment Phase 2 is not run. This is review evidence, not an accepted baseline.

## Changes that reach other models

- **Reference engines.** `reference_engines/vllm` and `reference_engines/sglang` are main's,
  byte for byte. The Ergo engines are separate variants that only Ergo packs select.
  Every engine image's tag still changes, because the `req-frontend` submodule pin
  (2cd7990c → ebe41ac, the dependency tag) is an input of each tag: `vllm` is now
  `vibesim-profiler-vllm:a6d3b28406f01dc2`.
- **`ergo_mxfp4_b200_tp8_ep8` (#147's pack)** gains `reference_engine: vllm-ergo`: its
  captures ran the Ergo image, which main's `vllm` engine is not. Its rendered simulation
  inputs are unchanged.
- **`sandwich_gated_residual_rms_norm/vllm_triton`** moves from `vllm_env` to
  `vllm_ergo_env`, because `vllm.models.ergo` exists only in the Ergo image. Its rows are
  unchanged.
- **Campaign tooling.** `reference_engine` (a pack variant or profile config), SGLang
  `--speculative-draft-model-path` rendering, and SGLang acceptance from per-round
  records all apply only when set, or only for an SGLang result without counters.
  Every other pack renders and calibrates as before (campaign tests over all packs).
- **profile_db** only adds rows.

## Dependencies

- #153 (merged): B300 (SM103) profiling fixes these captures and fills needed (CUDA 13 CUPTI, sm_103a MNNVL exchange, SM103 all-reduce fusion budget, B300 alias).

- **req-frontend** submodule at `ebe41ac` (the dependency tag; parent `2cd7990c`). It is not
  on `uw-syfi/request-factory`: checked 2026-12-04, no remote branch contains it and none
  has the tag's `spawned_by` column. It exists only in the local branch `dependency-tag`
  (also in wt-pd-cluster's submodule) and must be pushed before merge. Its parent
  `2cd7990c` is on the remote branch `build/vendored-openssl`.
- **Hugging Face.** The B300 vLLM diverse_100 capture is published as a replicate of
  `20261202`: `UW-SyFI/servingstudio-workload@7d68f431935093151b5f3dc3a870e2823c15b406`,
  `ergo_mxfp4/vllm_dspark_k8/diverse_100/capture/20261201/` (manifest.json, routes.u16,
  trace.csv with per-request acceptance, provenance.json; README row added). Its directory
  date is the local capture date (2026-12-01 America/Los_Angeles; 2026-12-02 04:29 UTC,
  the same UTC day as `20261202`). Both B300 packs pin it. No SGLang public preset or
  public sim preset is added (no SGLang routing capture).
- **profile_db:**

  | Kind | vLLM rows | SGLang rows |
  |---|---:|---:|
  | `paged_attn_batch_decode` | 2,744 | 17,137 |
  | `paged_attn_batch_prefill` | 2,361 | 2,370 |
  | `elementwise` | 722 | 1,057 |
  | `single_gemm` | 612 | 680 |
  | `flashinfer_attn_rect` | 480 | 0 |
  | `mega_moe_relu2_postnorm` | 23 | 137 |
  | `kv_cache_append` | 140 | 0 |
  | `gemm_fp32_output` | 68 | 0 |
  | `rms_norm` | 68 | 0 |
  | `silu_and_mul` | 68 | 0 |
  | `sandwich_gated_residual_rms_norm` | 68 | 0 |
  | `row_all_gather` | 21 | 27 |
  | `all_reduce` | 19 | 19 |
  | `cute_gemm_rs` | 30 | 0 |
  | `fused_ag_gemm` | 27 | 0 |
  | `moe_fused_topk` | 21 | 0 |
  | `moe_ep_reduce_scatter` | 21 | 0 |
  | `all_reduce_fusion` | 11 | 0 |

  Merged with `kernel-profile migrate-db` + `merge-db`: 0 conflicts, no row of main
  removed. Five SGLang decode-attention cells failed the FP8 reference check and are
  estimated from neighbouring batch sizes; their `outlier_reason` says so.

## Contribution licensing

- [ ] I have read the project's CLA.
- [ ] I have the right to submit this contribution.
- [ ] I have disclosed any third-party code or licensing restrictions.
- [ ] I understand that CLA acceptance must be recorded before this
      contribution can be merged.

Third-party material included or adapted here: the SGLang and vLLM alignment patches modify
Apache-2.0 sources (sgl-project/sglang `f27c133c`; vLLM as shipped in the Ergo image, `reference_engines/vllm-ergo`).
