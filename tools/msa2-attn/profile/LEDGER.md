# What costs time in prefill on B200?

These are the original measurements from `e9c4aa9c`. Reproduce them from that revision. The updated kernel and signed cold ladder are described in [the continuation report](../../../FINAL.md).

At 2,048 new rows after a 131,072-token prefix, the winning H16 kernel takes **144 µs**, about **1.78× the measured 80.63 µs cold gather envelope**. Its largest addition after the real page-gather stage is the score-to-probability path. The H128 FA4 winner takes **292 µs**; exponentiation and QK are the largest exposed compute costs. All CUPTI times below exclude the 256 MiB read displacement executed before every logical call. These are synthetic selections on B200, not a framework or B300 measurement.

## Floor, before interpreting a gap

The 2,048 rows select 4,178,944 valid tokens in total. They touch all 133,120 physical tokens present in the request. Counting each shared 256-byte KV once gives 34,078,720 compulsory KV bytes; counting it whenever a new query row consumes it gives 1,069,809,664 logical KV bytes. Q, output and page metadata bring the compulsory read/write totals to 43.57/12.58 MB at H16, and 102.29/100.66 MB at H128. At the compulsory boundary the arithmetic intensities are 1,067 and 2,362 FLOP/B, both above a ~402 FLOP/B dense-FP8/HBM ridge. At the logical selected-KV boundary they are only 56 and 448 FLOP/B. A hot-cache bandwidth divided into logical bytes is **not** a cold-call floor.

| Reference, µs | H16 | H128 | What it measures |
|---|---:|---:|---|
| Flat, unique HBM bytes | 8.92 | 25.80 | Measured B200 read/write surface using the unique compulsory byte totals |
| Selected-page gather envelope | 80.63 | 96.62 | Actual page IDs, causal tails, Q reads and BF16 output bytes; fastest of 16 checked, cold vector-LDG variants |
| Dense FP8 compute reference | 19.64 | 157.14 | Useful QK+PV FLOPs divided by measured 3.05 PFLOP/s GEMM |
| Resident H128 MMA microkernel | — | 115.64 | QK+PV already resident, measured 4.16 PFLOP/s; excludes gather and softmax |
| Final measured launch | 143.86 | 292.07 | 56.0% of the H16 gather-envelope efficiency; H128 is 53.8% of the dense reference or 39.6% of the resident-MMA reference |

The matched vector controls in `ledger-fa4/memory.csv` further separate the cost of rereading KV from that of table lookup. At H16/H128, streaming unique vectors took 9.55/27.64 µs. Repeating contiguous pages across query rows cost another 53.31/52.30 µs. Random physical placement changed these by −0.10/−0.11 µs (noise at this shape), while logical-to-physical lookup plus validity checks added 18.26/17.46 µs. This reached 81.01/97.28 µs, consistent with the independently measured gather envelope.

These independently measured stage capacities are not additive. The gather envelope also has its own addressing and checksum cost; a design-constrained gather-only stage with no full output can be faster. Output writes may stay in L2 until a later launch.

## H16: scope-preserving additive ladder

Every row of `ledger_h16.csv` is a cold CUPTI median from five windows in randomized order (`ledger_h16_windows.csv`). The layout is the production H16 swapAB kernel: original TMA page plan, original work partition and mbarrier phases. Rungs omit work at compile time, not by substituting fictitious throughput constants. NCU independently confirmed 2,048×256-thread CTAs, 120 registers/thread and 6.92 waves in every compile-time rung even as dead SMEM/TMEM allocations were pruned. The results telescope to the observed launch time; the increments are *marginal exposed costs*, not standalone costs.

| Rung | Total, µs | Added, µs |
|---|---:|---:|
| One empty CTA; full-size empty grid | 1.83 → 2.29 | 1.83 + 0.47 |
| Q read, launch and the otherwise-empty role/ring schedule | 24.62 | 22.32 |
| Logical page IDs → physical page IDs | 29.72 | 5.10 |
| Actual page TMA through those stages | 75.21 | 45.49 |
| QK UMMA | 84.76 | 9.56 |
| Mask, max, exp2, FP32 sum and FP8 P publication | 134.99 | 50.23 |
| PV accumulation, epilogue suppressed with runtime gate | 143.41 | 8.42 |
| Enable normalization and BF16 store, **same binary** | 146.68 | 3.28 |
| Remove the profiling control for the production call | **143.86** | **−2.82** |

The independent subladder (`ledger_h16_softmax.csv`) splits the ~50 µs score-to-P increment: QK 84.90 → TMEM score read, masking and row maximum 109.66 (+24.76) → affine and FP32 sum 120.52 (+10.87) → nonlinear exp 124.99 (+4.46) → FP8 P publication 135.75 (+10.77). Thus reducing TMEM/row-max handling and stage handoffs is a stronger H16 target than polynomial exp alone.

There is **no separate merge launch**. Compiling a witness-only epilogue changes the rest of the binary: that variant took 145.72 µs and gave a misleading negative store delta. The runtime gate compares the two paths without recompilation. `ledger_h16_ncu.csv` shows the real TMA rung read 43.57 MB from DRAM and moved 1.120 GB through L2; full attention read 43.59 MB / moved 1.148 GB. QK-only activated the tensor pipe for 9.1% of elapsed cycles, softmax reduced its active share to 5.6%, and adding PV raised it to 10.4%. Full launch barrier/long-scoreboard stall ratios were 4.01/2.63 per issue-active warp. The next levers are (1) reduce/overlap score-to-P work, and (2) remove stage handoffs without reducing pages in flight. Giving two softmax warpgroups independent output accumulators was measured and rejected (174.3 µs vs 143.9 µs at the target). The final H16 Proton trace confirms the MMA issuer now waits more for P than for K.

## H128: use the elected CuTe FA4 specialization

`ledger-fa4/ledger.csv` records the complete nested ladder from the kernel's owner; `ledger-fa4/ncu.csv` independently records the hardware counters. Its H16 column is the *padded FA4 comparison*, **not** the winning H16 kernel described above.

| Rung | H128 total, µs | Added, µs |
|---|---:|---:|
| Empty grid; TMEM and mbarrier allocation | 5.54 → 15.53 | 5.54 + 9.99 |
| Page metadata, then Q staging | 24.41 → 37.34 | 8.88 + 12.93 |
| Empty stage ring, actual 4 KiB TMA, then live role handoffs | 62.63 → 109.70 → 132.34 | 25.29 + 47.08 + 22.63 |
| QK UMMA | 189.96 | 57.63 |
| TMEM score read/mask/max; affine + FP32 sum | 199.68 → 206.68 | 9.72 + 7.00 |
| Nonlinear exponential; FP8 P publication | 266.02 → 267.72 | 59.35 + 1.70 |
| PV UMMA | 270.38 | 2.66 |
| Normalize and store BF16 output | **292.07** | **21.69** |

There is no separate merge. The small PV increment is overlap, not evidence of a 2.66 µs standalone PV: the elected kernel's already-resident PV microbenchmark took 54.2 µs. Full H128 NCU reports 113.29 MB DRAM read, 1.297 GB L2 **read** (1.453 GB total L2 traffic), 38.5% tensor activity and 7.9% DRAM throughput. The top two levers are the 59.35 µs exposed exponent cost, and the 47.92 µs combined empty-stage/role handoff costs. On the matching IKET trace, the MMA issuer waits 10.75 µs for P/O vs 4.35 µs for K, and the gather warp waits 20.64 µs for a reusable stage.

Reproduce H16 with `PYTHONPATH=. python tools/msa2-attn/ablate_prefill.py --controls` and `--soft-parts`. Use `--profile-all` under `ncu --profile-from-start off --cache-control all` to collect the hardware rungs in order. The original H128 ablation experiment and generated source are under `m4-explore/x-fa4/ladder/` in the parent workspace. Instrumented traces are not used to time production.
