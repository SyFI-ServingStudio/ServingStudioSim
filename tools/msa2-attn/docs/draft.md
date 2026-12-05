# Block-sparse single-vector MQA: first draft

**Contract.** Gather up to 128 logical pages of 16 tokens per query row through a block table. Q and the one shared K/V vector are unscaled E4M3; QK uses all 256 dimensions and V is the suffix after the 64 rotated coordinates. Return BF16 `[row, head, 192]`; ignore padding (`-1`) and future positions; empty selections return zero. Test 16 and 128 query heads. Profile the actual launches, never a scaled proxy.

**Baseline.** TileLang's `examples/deepseek_v32/sparse_mla_fwd_fp8.py` (upstream git blob `91e82c10e94da28fb0568279fcdea8b0cd3a4788`) is token-indexed, asserts power-of-two V (192 fails), and assumes V is the KV prefix. Adapt the online FP8 algorithm: one Q tile per CTA, gather token indices from block IDs and a page table inside the launch, score all of K, and use the V suffix for PV. No costly materialized expansion outside the clock. Correctness is against an independently indexed FP32 PyTorch softmax. Compare measurements to B200 512+64 FlashMLA rows for order of magnitude only: different heads, index locality, KV layout and V.

**Ranked candidates.** (1) Baseline as above; low integration risk but a serial 32-iteration critical path at batch 1. (2) Split the selected pages among CTAs, then merge FP32-normalized partials with online LSE; should improve underfilled decode/verify. Keep row-outer CTA and broadcast a page across heads. (3) Revisit larger calls only with profile evidence; e.g. more efficient head tile or prescaling probabilities. Risks: non-power-of-two V layouts, underfilled tensor core, unnecessarily high compile count, artificial L2 reuse, softmax rounding under FP8 PV, empty/all-masked splits.

**Decision loop.** First run `python tools/msa2-attn/bench.py --smoke` inside an allocated B200. Then `python tools/msa2-attn/bench.py --sweep`. Compare B200 same-input/time-method results (including the exact page-gather data-movement benchmark and analytic bytes/peak). Inspect Nsight counters on the slowest representative shapes. Only select a second backend with repeatable measured wins on relevant shapes and passing oracle checks. Register and smoke the public profiler separately; B300 needs real measurements by its coordinator.

## SM100 prefill: source map and swapAB experiment

- **[DeepGEMM, `09e7d8e`](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf):** `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh:65–98,129–150` puts gathered tokens on UMMA M=128 and query heads on N, partitions TMA/MMA/epilogue, and allocates a persistent stage ring. `sm100_sparse_mqa_logits.cuh:370–411,416–460` issues UMMA from its own warp and gathers from the selected block table in copy warps. `sm100_fp8_fp4_mega_moe_inference.cuh:167–170,780–851,920–942,986–1014` swaps AB, pipelines indexed tokens and shows legal 1-/2-CTA matrix geometries; we do **not** use FP4 expert scales.
- **[FA4, `cee7060`](https://github.com/Dao-AILab/flash-attention/blob/cee7060/flash_attn/cute/flash_fwd_sm100.py):** `flash_attn/cute/flash_fwd_sm100.py:449–479,519–545,1407–1431,2437–2519` puts S/O in TMEM, separates MMA, softmax and correction groups, and signals each stage using mbarriers. `softmax.py:350–361` is the thresholded max correction; `flash_fwd_sm100.py:2821,2961–2969` discusses partial exp2 emulation and the FP8 peak bound. Its Q-tile block-sparse mask is not the MQA per-token mask. **Operand constraint:** FA4's regular PV can source P from TMEM as its *left* operand. With swapped PV (`Vᵀ Pᵀ`), P is the *right* operand: SM100 UMMA's B descriptor is shared memory, not TMEM (CUTLASS `mma_sm100_umma.hpp`, `SM100_MMA_F8F6F4_SS` / `_TS`). Keep S and O in TMEM and stage P in SMEM, rather than claiming an illegal TMEM B path.
- **[FlashMLA V3.2, `15f13e5`](https://github.com/deepseek-ai/FlashMLA/tree/15f13e5):** `csrc/sm100/prefill/sparse/fwd/head64/{config.h,phase1.cuh}` uses BF16 QK/PV UMMA and TMA gather4; the original QK576/V512 and hard-coded TMEM arrangement do not carry over. Our row-outer check emits FP8 UMMA and loads each K once. The swapped check evaluates `K[128,256] Qᵀ[256,H]` and `Vᵀ[64+128,128] Pᵀ[128,H]` without padding TP8 heads. First measure correctness and independent/saturated timings for synchronous stages, then overlap producer, MMA and softmax/correction through staged mbarriers. Only add multicast when both CTAs reuse the same operand; independent selections cannot be presumed equal.

## H16 prefill continuation

At R2048 after 131072 cached tokens the takeover reproduced the 80.78 µs gather
envelope and 144.34 µs production median. The experiments retain the original
FP8 inputs, FP32 accumulation, causal/padding semantics and BF16 suffix.
First publish P before reducing the tile denominator. Then test per-head scale
decisions, compile-time scheduling of the sixteen tiles, and a wider softmax
group. For each candidate check every head on adversarial rows and compare the
same cold CUPTI rung ladder, including runtime-gated output. Promote only after
a same-device comparison at the AgentX and TraceLab bucket medians. Prioritize
the 8,093-row small-TP8 chunks and the 6,311–6,455-row large-TP8 chunks. Keep
the original twelve prefixes and twelve end contexts for comparison, both
Blackwell builds, and the canonical profiling-image oracle. Preserve the four
existing prefill registrations.
