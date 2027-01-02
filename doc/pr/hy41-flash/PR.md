# feat(hy41): Hy4.1-flash on SGLang, B200 TP2, with its DFly draft

## Purpose

Model Tencent Hy4.1-flash (`RadixArk/Hy4.1-flash-NVFP4`) as SGLang's image for it serves it on 2x B200, with the DFly draft at 7 draft
tokens, and check it against a capture.

- **Arch.** `hy41_flash_sglang_nvfp4_dfly`, a crate of its own in `simulator/models/hy41_flash/`.
- **Kernels.** Five new kinds and SGLang's backends of the existing ones, 9,948 B200 rows.
- **Engine.** `reference_engines/sglang-hy41/`: the pinned image and one capture patch. The kernels are profiled in it.
- **`model.work`** for the model and its draft, with the location map.
- **Presets.** Public arch and simulation presets, and the alignment pack `hy41_flash_nvfp4_b200_sglang_dfly`.

[`README.md`](README.md) has the modeling notes, the causes of the misses and the known gaps.

## Test Plan

`just test-cpu`, `just test-presets`, `just test-arch-golden`, `just test-gpu`, and alignment Phase 1. Alignment Phase 2 (chunks of 2048
to 8192 tokens, 1 to 128 requests in flight, context up to 123k; seven more cases) is declared in the pack and not run yet.

## Test Result

| Tier | Result |
|---|---|
| `just test-cpu`, Python | 8,275 passed, 48 skipped |
| `just test-cpu`, Rust | 0 failed |
| `just test-presets` | 315 passed, 1 skipped |
| `just test-arch-golden` | 758 tests, 4 failed, all four also without this change |
| `just test-gpu` (B200) | 17 passed, 3 skipped |

The four golden failures: three `kimi_k31` tests lack `profile.db` rows, and
`kernels_say_truly_what_their_price_past_the_grid_rests_on` lacks a table of `fused_fp8_qkv_kv_cache`. The GPU tier warns that
`llama3_8b` reads 1.6-2.6% above its golden; the same numbers came out before this change. It ran before the review fixes, which move no price of it.

### Check 1, diverse_100

| Steps | Phase | Kernel signed | Kernel absolute | Coverage | Multiplier |
|---:|---|---:|---:|---:|---:|
| 2,803 | all | +2.96% | 4.67% | 99.92% | 1.0133 |
| 2,670 | verify (with draft) | +7.01% | 7.27% | 99.92% | 1.0133 |
| 133 | prefill | -1.64% | 1.72% | 99.92% | 1.0133 |

### End to end, diverse_100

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

Generated table: [`alignment_phase1.md`](alignment_phase1.md), beside [`metrics_phase1.json`](metrics_phase1.json).

### Out of tolerance

- `tp2_c8192_s128/01_tp2_diverse_100` **scheduled_kv_mean_pct** -3.70% exceeds 1

The pack gives every request one acceptance curve. With each request's own acceptance the error is -0.22%. `README.md` has the measurements.

## Dependencies

- SGLang's Hy4.1-flash image, digest in `reference_engines/sglang-hy41/BASE.yaml`.
- The routing capture in `UW-SyFI/servingstudio-workload`, pinned at `4a54dc1630312f07df8a9bd951d236fd7ef41cc8`.
- `profiling/profile_db/` gains 9,948 B200 rows. No row of main changes.

## Contribution licensing

- [ ] I have read the project's CLA.
- [ ] I have the right to submit this contribution.
- [ ] I have disclosed any third-party code or licensing restrictions.
- [ ] I understand that CLA acceptance must be recorded before this
      contribution can be merged.
