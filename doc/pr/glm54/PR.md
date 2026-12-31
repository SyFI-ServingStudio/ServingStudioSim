# feat(glm54): GLM-5.4 on vLLM, B200 DP8/EP8, without speculation and with DFlash2

## Purpose

Model GLM-5.4 (`Inferact/GLM-5.4-NVFP4`) as a vLLM nightly serves it on 8x B200 with data-parallel attention and expert-parallel
MoE, and check it against captures of two deployments: plain decode, and DFlash2 with 7 draft tokens.

- **Arch.** `glm54_vllm_nvfp4_dp_attn_ep_moe` and `glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2`. The program runs the checkpoint's 78 layers as
  106 visits, with the second cycle's extra 128-token KV window.
- **Kernels.** Seven new kinds, and vLLM's NVFP4-cache backends of the two sparse MLA kinds. `mega_moe` takes NVFP4 experts with an
  MXFP8 shared expert.
- **Engine.** `reference_engines/vllm-nightly/`: a pinned nightly image and six capture patches. The kernels are profiled in it.
- **`model.work`** for GLM-5.4 and the DFlash2 draft, with the location map.
- **Presets.** Public arch and simulation presets of both deployments, and the alignment pack `glm54_nvfp4_b200_dp8_ep8`.
- **Changes that reach other models.**
  - `SparseLatentAttention` has a field for the pattern of the selected indices. GLM-5.2 and Kimi K3.1 keep theirs.
  - `dsa_sparse_mla_attention` has a grid of its own for its NVFP4 backends, and limits their launches to 65,535 rows. No other
    model uses these backends.

[`README.md`](README.md) has the modeling notes, the causes of the misses and the known gaps.

## Test Plan

`just test-cpu`, `just test-presets`, `just test-arch-golden`, `just test-gpu`, and alignment Phase 1 of both deployments. The full matrix
(alignment Phase 2) is not declared or run.

## Test Result

| Tier | Result |
|---|---|
| `just test-cpu`, Python | 7,998 passed, 49 skipped |
| `just test-cpu`, Rust | 0 failed |
| `just test-presets` | 315 passed, 1 skipped |
| `just test-arch-golden` | 731 tests, 4 failed, all four also without this change |
| `just test-gpu` (B200) | 17 passed, 3 skipped |

The four golden failures: three `kimi_k31` tests lack `profile.db` rows, and
`kernels_say_truly_what_their_price_past_the_grid_rests_on` lacks a table of `fused_fp8_qkv_kv_cache`.

### Check 1, diverse_100

| Deployment | Steps | Phase | Kernel signed | Kernel absolute | Coverage | Multiplier |
|---|---:|---|---:|---:|---:|---:|
| Plain | 987 | all | -4.00% | 4.24% | 99.68% | 1.0039 |
| Plain | 662 | decode | +0.54% | 0.64% | 99.68% | 1.0039 |
| Plain | 325 | mixed | -5.06% | 5.08% | 99.68% | 1.0039 |
| DFlash2 | 512 | all | -4.89% | 4.92% | 99.70% | 1.0045 |
| DFlash2 | 213 | decode | -0.55% | 0.62% | 99.70% | 1.0045 |
| DFlash2 | 299 | mixed | -5.39% | 5.41% | 99.70% | 1.0045 |

### End to end, diverse_100

| Deployment | Metric | Simulated | Measured | Error |
|---|---|---:|---:|---:|
| Plain | TTFT p50 | 822.3 ms | 914.6 ms | -10.1% |
| Plain | TTFT p90 | 6,840.9 ms | 7,233.0 ms | -5.4% |
| Plain | TTFT p99 | 10,649.4 ms | 10,983.9 ms | -3.0% |
| Plain | TPOT p50 | 48.2 ms | 51.9 ms | -7.2% |
| Plain | TPOT p90 | 151.0 ms | 166.2 ms | -9.2% |
| Plain | TPOT p99 | 178.5 ms | 182.5 ms | -2.2% |
| Plain | E2E mean | 44,224.0 ms | 45,126.0 ms | -2.0% |
| Plain | E2E p50 | 15,697.3 ms | 17,532.8 ms | -10.5% |
| Plain | E2E p99 | 206,966.4 ms | 204,664.4 ms | +1.1% |
| DFlash2 | TTFT p50 | 641.9 ms | 873.3 ms | -26.5% |
| DFlash2 | TTFT p90 | 6,921.6 ms | 6,767.0 ms | +2.3% |
| DFlash2 | TTFT p99 | 10,392.6 ms | 11,006.9 ms | -5.6% |
| DFlash2 | TPOT p50 | 18.0 ms | 19.3 ms | -7.0% |
| DFlash2 | TPOT p90 | 74.0 ms | 73.8 ms | +0.2% |
| DFlash2 | TPOT p99 | 93.8 ms | 94.5 ms | -0.7% |
| DFlash2 | E2E mean | 17,651.2 ms | 18,291.5 ms | -3.5% |
| DFlash2 | E2E p50 | 8,703.7 ms | 10,682.2 ms | -18.5% |
| DFlash2 | E2E p99 | 89,485.1 ms | 95,654.8 ms | -6.4% |

Generated tables: [`alignment_phase1.md`](alignment_phase1.md) and [`alignment_phase1_dflash2.md`](alignment_phase1_dflash2.md), beside their
metrics JSON.

### Out of tolerance

- `dp8_c2048_s64/01_dp8_diverse_100` **decode_batch_mean_pct** -1.48% exceeds 1
- `dp8_c2048_s64/01_dp8_diverse_100` **iterations_pct** +1.50% exceeds 1
- `dp8_c2048_s64/01_dp8_diverse_100` **prefill_tokens_mean_pct** -1.48% exceeds 1
- `dp8_c2048_s64/01_dp8_diverse_100` **scheduled_kv_mean_pct** -1.48% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **decode_batch_mean_pct** +6.05% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **iterations_pct** -6.51% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **prefill_tokens_mean_pct** +6.97% exceeds 1
- `dp8_c2048_s64_dflash2/02_dp8_dflash2_diverse_100` **scheduled_kv_mean_pct** +8.90% exceeds 1

Mixed steps read short because rows start from a clean L2 cache and the engine's kernels do not, and because the GPUs run at
their power cap. DFlash2 takes fewer steps because every request gets the same acceptance curve. The cause of the plain
deployment's 1.5% is not isolated. `README.md` has the measurements.

## Dependencies

- vLLM nightly `c314ea5e`.
- The routing capture in `UW-SyFI/servingstudio-workload`, pinned at `8029263771d1dbe32dacf0845359f32f379700aa`.
- `profiling/profile_db/` gains 11,092 B200 rows. No row of main changes.

## Contribution licensing

- [ ] I have read the project's CLA.
- [ ] I have the right to submit this contribution.
- [ ] I have disclosed any third-party code or licensing restrictions.
- [ ] I understand that CLA acceptance must be recorded before this
      contribution can be merged.

Third-party material included or adapted here: none.
