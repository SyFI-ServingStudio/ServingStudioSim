# Amazon Ergo MXFP4 + DSpark (B200 NVL8 TP8/EP8) — Modeling & Evidence

## 1. Deployment Modeled

- **Target checkpoint:** `Amazon-FMR/Ergo` (snapshot `5700ec7df58ec686f71aff5705e640c03aa530f9`)
  - 64 layers: layer 0 dense MLP (`intermediate_size = 16384`, non-gated ReLU^2, BF16), layers 1–63 MoE (256 routed experts, top-8, `moe_intermediate_size = 2048`, non-gated ReLU^2, MXFP4 weights).
  - Hybrid 3:1 GQA attention (`hidden_size = 8192`, `num_attention_heads = 64`, `num_key_value_heads = 8`, `head_dim = 128`): 48 sliding-window (`sliding_window = 512`) RoPE layers + 16 global NoPE layers (`layers 3, 7, ..., 63`).
  - Sandwich gated residual RMSNorm (`_residual_norm_kernel`) around attention and FFN blocks.
- **Draft checkpoint:** `Amazon-FMR/Ergo-dspark` (snapshot `dd6ea892381880c614a3b6167efb37ebd6dc781f`)
  - DSpark k=8 speculative proposer: 5 SWA-32768 BF16 layers (`FLASH_ATTN` backend, dedicated `--draft-kv-pool`), Markov head, probabilistic draft sampling, block rejection sampling.
- **Hardware & serving stack:** 1x HGX B200 NVL8 (8x NVIDIA B200, SM100, NVSwitch NVLS enabled), TP8 attention with sequence-parallel MoE/norm, EP8 MoE (`--moe-backend deep_gemm_mega_moe`), `--max-num-batched-tokens 8192`, `--max-num-seqs 64`, `--max-model-len 131072`, `--gpu-memory-utilization 0.90`, `--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`, `--enable-prefix-caching`, `--async-scheduling`, `--enable-batch-sharded-sampling`, `FULL_AND_PIECEWISE` CUDA graphs (`max_prefill_cudagraph_capture_tokens=8192`, `max_decode_cudagraph_capture_requests=64`).
- **Capture engine image:** `vllm/vllm-openai:amazon-fmr-ergo` (`sha256:ff45b54f0a0b04ff40c4d7f114dffe4110003767d275907331e310dab360ed37`, upstream commit `7fd7b0f9381ec3f4582b0e756eeffe720b6ce6be`, PyTorch 2.14+cu130).

## 2. Memory & KV Cache Accounting

- **Per-GPU model weights:** `88.42 GiB/GPU` (`86.88 GiB` target + `1.54 GiB` DSpark draft, both Markov matrices whole on every rank), verified by Rust unit test `per_gpu_weight_bytes_match_live_capture`.
- **KV cache layout** (matching vLLM `--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window` + `--draft-kv-pool`):
  - 48 SWA-512 layers: BF16 KV (`24,576 B/tok/GPU`).
  - 16 global NoPE layers: FP8 KV (`4,096 B/tok/GPU`).
  - 5 DSpark draft SWA-32768 layers: BF16 KV (`2,560 B/tok/GPU`).
  - Live vLLM log (`profile_workload`): `50.00 GiB` target KV pool (`204,800` blocks -> `attn_gpu_memory_gb = 53.687091` GB) + `7.61 GiB` draft KV pool (`99,777` blocks) inside `63.18 GiB` available KV memory.

## 3. L1 Kernels

Four new L1 kinds, two extended L1 kinds, and eight reused L1 kinds cover all 83 kernels (`6,393` specs, `0` missing on `NVIDIA B200`):

- **New kinds (4):**
  - `mega_moe_relu2_postnorm`: SM100 DeepGEMM MegaMoE fused dispatch + MXFP4 up-proj + ReLU^2 + MXFP4 down-proj + combine + post-norm (`profiling/kernels/mega_moe_relu2_postnorm.py`, `profiling/runners/moe/mega_moe_relu2_postnorm.py`, `simulator/src/timing/kernels/mega_moe_relu2_postnorm.rs`).
  - `fused_ag_gemm`: PyTorch SymmMem fused all-gather + GEMM (`vllm_symm_mem`, `M >= 2048` via `VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS=2048`) captured inside a CUDA graph with GPU-side rank sync (`torch.cuda._sleep` + 1-elem `all_reduce`).
  - `cute_gemm_rs`: CuTe-DSL fused GEMM + reduce-scatter (`vllm_cutedsl`, `M >= 1024` via `VLLM_ENABLE_GEMM_RS=1`) captured inside a CUDA graph with GPU-side rank sync.
  - `sandwich_gated_residual_rms_norm`: Ergo's Triton `_residual_norm_kernel` (`vllm_triton`).
- **Extended kinds (2, backward compatible):**
  - `paged_attn_batch_decode`: optional `sliding_window` and `q_len` (speculative verify `q_len = 9`) plus BF16 KV (`trtllm_gen`).
  - `paged_attn_batch_prefill`: optional `sliding_window` plus BF16 KV (`trtllm_gen`).
- **Reused kinds (with B200 rows added where needed):**
  - `row_all_gather` & `moe_ep_reduce_scatter` (`mnnvl_lamport`, filled `H=8192` rows), `all_reduce_fusion`, `single_gemm`, `gemm_fp32_output`, `moe_fused_topk`, `rms_norm`, `residual_rms_norm`, `silu_and_mul`, `kv_cache_append`, `elementwise`, `fa4_varlen_attention`, `flashinfer_attn_rect` (BF16 extension), `fused_sample` (`torch_vllm`).

## 4. Check 1 — Per-Iteration & Per-Operation Kernel Evidence

From `logs/20261202_ergo_phase0_c8192_pw/01_tp8_ep8_diverse_100/analysis_kernel/reports/alignment_iteration_report.json` (2,754 paired iterations, 95 nsys label rules, `FillFunctor` / `preprocess` / `bookkeep` strictly unmapped):

- **Mapping coverage:** `measured_duration_fraction = 97.29%` (`21,104.5 / 21,692.4 ms`), `measured_critical_path_fraction = 99.02%` (`57,047.3 / 57,614.1 ms`), `simulated_workload_fraction = 99.92%`.
- **Overall error:** `kernel_abs_pct = +4.75%`, `kernel_signed_pct = -0.25%` (`57,614.1 ms` measured vs `57,471.8 ms` simulated; decode `+2.19%` signed / `3.92%` abs; mixed `-7.05%` signed / `7.07%` abs).

Top 15 operations by total measured time across all 2,754 iterations:

| Operation | n | Measured (ms) | Simulated (ms) | Delta (ms) | Signed |
|---|---:|---:|---:|---:|---:|
| `mega_moe.fused` | 2754 | 31,972.6 | 32,803.0 | +830.3 | +2.60% |
| `attn.decode` | 2750 | 4,212.2 | 4,228.4 | +16.2 | +0.38% |
| `dspark.draft` | 2754 | 3,299.7 | 2,889.9 | -409.8 | -12.42% |
| `attn.prefill` | 139 | 2,330.1 | 2,257.0 | -73.1 | -3.14% |
| `layer.post_norm` | 2754 | 2,026.4 | 2,252.8 | +226.4 | +11.17% |
| `attn.wo_fused_rs` | 130 | 1,617.1 | 1,672.1 | +55.0 | +3.40% |
| `attn.wqkv_fused_ag` | 1135 | 1,607.5 | 1,570.3 | -37.2 | -2.31% |
| `attn.wqkv_gemm` | 2628 | 1,387.3 | 1,716.9 | +329.5 | +23.75% |
| `sp.all_gather` | 2754 | 1,336.4 | 1,555.2 | +218.8 | +16.37% |
| `sp.reduce_scatter` | 2742 | 1,305.3 | 1,327.8 | +22.5 | +1.73% |
| `mega_moe.router` | 2754 | 1,139.8 | 1,473.6 | +333.8 | +29.28% |
| `mega_moe.topk` | 2754 | 1,039.5 | 584.5 | -454.9 | -43.77% |
| `attn.wo_gemm` | 2624 | 909.1 | 967.2 | +58.1 | +6.39% |
| `attn.qk_norm_rope` | 2754 | 666.2 | 398.3 | -267.8 | -40.20% |
| `attn.kv_append` | 2754 | 579.2 | 654.2 | +75.0 | +12.95% |

## 5. Check 2 & Check 3 — Duty Cycle and E2E Simulation

- **Measured GPU duty-cycle multipliers** (`analysis_kernel` `measured_gpu_cycle_ms / measured_ms`):
  - Overall `recommended_gpu_time_multiplier = 1.0229`.
  - Pure decode (`FULL` CUDA graph, `n = 2,614`): `1.0145` (`43,004.7 / 42,387.9 ms`), declared as pack `gpu_time_multiplier`.
  - Prefill/mixed (`PIECEWISE` CUDA graph with 64 eager attention dispatches, `n = 138`): `1.0542` (`15,897.4 / 15,080.3 ms`), declared as `worker.prefill_gpu_time_multiplier`.
- **E2E alignment** (`diverse_100`, 100 requests, 135,244 output tokens):
  - Output throughput: `1,018.94 vs 1,019.14 tok/s` (`+0.02%`).
  - Total span / iterations: `132,711.2 vs 132,689.9 ms` (`-0.016%`), `6,056 vs 6,056` iterations (`+0.00%`).
  - Mean iteration cycle: `21.918 vs 21.914 ms` (`-0.02%`).
  - Mean E2E latency: `7,639.7 vs 7,517.9 ms` (`-1.59%`, p50 `2,690.0 vs 2,626.6 ms`).
  - Mean server TPOT: `10.31 vs 9.91 ms` (`-3.94%`, p50 `7.86 vs 7.22 ms`).
  - Mean server TTFT: `693.5 vs 603.5 ms` (`-12.98%`, p50 `293.5 vs 260.4 ms`, p90 `2,136.0 vs 1,952.6 ms`).

## 6. Known Gaps

1. **Prefill / mixed MegaMoE latency gap (`server_ttft_mean_pct = -12.98%`):** At `T=8192` prefill chunks, `mega_moe.fused` runs `59.57 ms` p99 in live 8-rank serving vs `53.16 ms` in isolated L1 profiling (-6.4 ms, ~101 us/layer across 63 layers) due to cross-rank NVSHMEM dispatch skew and back-to-back L2/thermal state; combined with -1.5 ms on `attn.qk_norm_rope` + `mega_moe.topk`, this produces the `-7.05%` mixed Check 1 delta and `-12.98%` mean TTFT under queued burst arrivals.
2. **Decode bs=1 over-prediction (+9.53%):** At `M = 9` tokens (1 decode request x 9 verify tokens), isolated microbenchmarks for `mega_moe.fused`, `attn.wqkv_gemm`, and `mega_moe.router` run slightly slower than inside a fused FULL CUDA graph.
3. **Stochastic KV occupancy delta (`scheduled_kv_mean_pct = -1.58%`):** Independent per-request speculative acceptance draws shift individual long-context completion boundaries slightly even when total iterations (`+0.00%`) and decode batch (`+0.21%`) match.
4. **Reference engine base:** `reference_engines/vllm/BASE.yaml` remains on upstream `c5db9bd` so existing models and arm64 GB200 are unaffected. Re-capturing Ergo requires `vllm/vllm-openai:amazon-fmr-ergo` (`sha256:ff45b54f0a0b04ff40c4d7f114dffe4110003767d275907331e310dab360ed37`) with the vLLM instrumentation patches (nsys window, iteration metrics, token corpus).

## 7. Reproduction

```bash
# Check pack and run CPU tests
uv run python -m launcher alignment-campaign check --pack ergo_mxfp4_b200_tp8_ep8
just test-cpu

# Reproduce Phase 1 alignment (requires captured profile_{workload,nsys,corpus})
OUT=logs/20261202_ergo_phase0_c8192_pw
uv run python -m launcher alignment-campaign render --pack ergo_mxfp4_b200_tp8_ep8 --host <host.yaml> --out-root "$OUT" --alignment-phase 1
uv run python -m launcher alignment-campaign label --pack ergo_mxfp4_b200_tp8_ep8 --out-root "$OUT" --alignment-phase 1 --refresh
for phase in timing_predict analysis_kernel simulation analysis_e2e; do
  uv run python -m launcher alignment-campaign run --pack ergo_mxfp4_b200_tp8_ep8 --out-root "$OUT" --alignment-phase 1 --phase "$phase" --refresh
done
uv run python -m launcher alignment-campaign extract --pack ergo_mxfp4_b200_tp8_ep8 --runs "$OUT" --alignment-phase 1 --out "$OUT/metrics_phase1.json"
uv run python -m launcher alignment-campaign compare --pack ergo_mxfp4_b200_tp8_ep8 --measured "$OUT/metrics_phase1.json" --alignment-phase 1 --markdown
```
