**CuTe decode/verify: measured four-shape ledger (B200).** Full disjoint request pools, nine causal rows/request, 128 Ki tokens, 268,435,456 B read displacement before each CUPTI logical invocation. All attention values include the real dispatch. This is the CuTe ledger, not the independent split_decode or explorer Gluon controls. Times µs; A–E are cumulative within the main kernel, and parentheses are signed marginal costs versus the preceding main rung. The separate page-map and split merge are counted only once in Full.

|Shape|S1: 16 req H16|S2: 4 req H128|S3: 128 req H16|S4: 128 req H128|
|---|---:|---:|---:|---:|
|Unique read/write MB|70.31/0.885|18.64/1.769|562.33/7.08|595.36/56.62|
|Intensity FLOP/B|59.3|413.4|59.3|414.2|
|Empty launch|1.73|1.47|1.74|1.48|
|Flat R/W / exact page gather|12.14/17.12|5.37/7.23|77.22/108.14|84.09/122.52|
|A: same-grid paged TMA + protocol|15.33 (−1.79)|10.23 (+3.01)|97.07 (−11.08)|163.38 (+40.86)|
|B: +QK/score handoff|16.03 (+0.70)|10.89 (+0.66)|106.70 (+9.63)|175.33 (+11.95)|
|C: +mask, exp, normalization state, FP8 P|16.35 (+0.32)|12.09 (+1.20)|109.15 (+2.45)|192.50 (+17.17)|
|D: +PV/accumulator rescale|16.88 (+0.53)|12.42 (+0.33)|113.43 (+4.28)|207.62 (+15.13)|
|E: +epilogue, partial/final write|17.09 (+0.20)|13.51 (+1.09)|117.78 (+4.36)|226.59 (+18.97)|
|Separate page map / merge|0 / 0|2.94 / 5.10|0 / 0|3.54 / 0|
|**Full; % flat / % page**|**17.09; 141% / 100%**|**21.55; 401% / 298%**|**117.78; 153% / 109%**|**229.79; 273% / 188%**|

Ridge is ~403 FLOP/B (3.053 PF/s measured GEMM, 7.58 TB/s measured stream). S1/S3 are bandwidth-side; S2 is latency dominated despite its intensity. S4's attainable MMA floor is 88.46 µs, exp-only 68.50 µs (nominal); the measured same-page comparator is higher. Negative page→A on H16 is real: its pipelined one-row native ring beats the independent checksum-grid gather. H16 rungs were verified against every copied word of the actual ring; no measured row triggered fallback. For H128 A–E all emitted 44 static TMA sites; MMA sites 0/16/16/40/40, exp sites 0/0/130/130/130. Independent filtered stages close within 0.34 µs (<0.2% on S4); do not sum overlapping warp lifetimes.

**Top causes.** H16: flat→actual paged ring costs +3.19/+19.85 µs; QK/handoff +0.70/+9.63. NCU read 70.81/566.19 MB DRAM, L2 R/W 148.2/1.35 and 1191.5/10.69 MB, tensor-active 5.47%/7.31%. 73%/68% of long-scoreboard PC samples were the score-ready barrier. H128 S2: separate page-map+merge costs 8.04 µs; the merge reads 7.12 MB in NCU replay, 25.33 long-scoreboard cycles per issued instruction. H128 S4: (1) the dual K/V page pipeline costs +40.86 µs above the single-page gather, before math; rung A reads 595.74 MB DRAM versus 1739.30 MB L2, 0% tensor active. (2) Softmax and PV/epilogue add 17.17 and 34.10 µs respectively. Full NCU body: 594.98 MB DRAM read, 50.82 MB write, 1917.91 MB L2, 26.85% tensor-active, 3.42 long-scoreboard cycles/issue. Next targets: reduce K/V fetch duplication and protect PV/epilogue overlap; for underfilled H128, eliminate the extra merge traffic. The K-only and protocol-only controls below distinguish transfer cost from the handshakes.

**Separating transfer from protocol.** Suppressing both K/V TMA copies and setting the expected transfer bytes to zero left the actual scheduler, Q load, tile loops, and role handshakes. This took 8.028 µs at S2 and 128.299 µs at S4. Admitting K while holding V off cost another 1.496 / 20.206 µs. Enabling V added 0.707 / 14.875 µs. These are signed increments in the *same pipelined implementation*, not estimates of independent DRAM transfer times. In particular, the baseline handshake cost remains when both transfers are disabled; duplicate V loads cannot explain all of the gap.

The prefix experiments for `split_decode` are in `evidence/split-ladder.csv`, with signed differences and the interaction from the crossed QK+PV-without-softmax control in `evidence/split-ladder-deltas.csv`. The old R9 and R72 H128 gaps are now resolved: the R9 call spends 10.49 µs on its split merge, while the R72 design spends 32.37 µs more than its independent page-gather comparator *before admitting any MMA*. Source-counter measurements are in `evidence/split-ladder-ncu.csv`. The Gluon explorer has separate A–F ladders: see `evidence/explorer-v4-s1-s2.csv` for the final split merge and `evidence/explorer-v3-ledger.csv` for the unsplit paths retained in v4.

## Persistent H128 with one KV stream

Each CTA loads a selected 4 KiB page once into a four-slot SW64 ring. QK reads all 256 key components and PV reads the final 192 from the same slot. The producer releases the slot after PV. The softmax warps materialize the rounded E4M3 probability quartets, then form an E4M3 residual from each rounded pair. Both planes contribute to PV. This kept small differences between signed values within the FP32 oracle tolerance. When a CTA will process another row, two warps stage that row’s query and page map while the MMA and correction warps finish the current row.

The following B200 timings are complete cumulative rungs in microseconds. Every rung starts with 256 MiB of cache displacement. The ring control checks a word from every eighth selected page. The separate unique-page experiment checks every word. At S2 the four-way context split uses a coalesced FP32 partial layout and a separate reduction. At S4 the main kernel directly writes BF16 output. [Rungs and repeats](evidence/stream-final/h128-stream-ledger.csv) · [Hardware counters](evidence/stream-final/counters-stream-1152.csv)

| Cumulative work | S2, 4×9 | Increment | S4, 128×9 | Increment |
|---|---:|---:|---:|---:|
| CTA setup, Q and page map | 4.13 | 4.13 | 27.12 | 27.12 |
| Single-stream page ring | 7.82 | 3.69 | 103.66 | 76.54 |
| Add consumer synchronization | 8.56 | 0.73 | 105.11 | 1.45 |
| QK | 9.26 | 0.70 | 113.64 | 8.53 |
| Softmax and two probability planes | 11.55 | 2.29 | 156.52 | 42.88 |
| PV and rescale | 12.72 | 1.17 | 173.89 | 17.37 |
| Output epilogue | 14.32 | 1.60 | 190.02 | 16.13 |
| Complete call | 18.56 | 4.24 | 189.66 | −0.36 |

At S4 the old K/V loader rung measured 163.38 µs and the single-stream ring measured 103.66 µs. NCU counted 1.34 GB of L2 traffic for the complete new main kernel, down from 1.92 GB, with 600 MB of DRAM reads and 47.6% tensor-active cycles. The resident-tile control sustained 4.168 PFLOP/s. At S4 the logical one-plane arithmetic takes at least 64.9 µs at that rate, and the two-plane implementation issues 386.5 GFLOPs, equivalent to 92.7 µs. The S4 main and full rungs launch the same kernel. The −0.36 µs difference illustrates the repeat variation. [MMA measurement](evidence/stream-controls/resident-mma.txt) · [Warp intervals](evidence/stream-final/h128-stream-iket.csv)

At the primary 1×9@186K shape, setup, ring, QK, softmax, PV, main and complete took 3.98, 5.91, 6.81, 8.12, 8.80, 10.43 and 13.51 µs. At 81×9@118K those rungs took 17.48, 65.68, 73.17, 101.21, 110.67, 121.30 and 121.23 µs. These are signed marginal costs within the named pipelines. [All seven primary H128 ladders before the final-wave split](evidence/stream-final/workload-h128-ledger.csv)

A final wave that occupies at most a quarter of the SMs splits each remaining row across four or eight CTAs. The full waves still use the persistent single-stream mainloop. Participating CTAs keep their TMEM reservation into the final wave, and the reducer touches only its rows. At 34×9@150K the 296-row prefix took 53.02 µs. Running the prefix and adding tail setup, ring, synchronization, QK, softmax, PV and epilogue gave 53.94, 55.71, 56.10, 56.37, 57.61, 58.11 and 59.66 µs. The ten-row reduction brought the call to 62.84 µs in this ladder. At 99×9@147K the corresponding main and full rungs took 150.46 and 153.57 µs, including an eight-way split of the last three rows. The prefix-only and combined-prefix rungs compile independently, which permits negative increments. [Three final-wave ladders](evidence/stream-final/tail-ledger.csv) · [Per-warp prefix and tail](evidence/stream-final/tail-iket.csv) · [NCU](evidence/stream-final/tail-counters-891.csv)
