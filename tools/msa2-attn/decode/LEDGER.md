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
