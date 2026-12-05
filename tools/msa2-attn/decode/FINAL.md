# MSA2 decode and verification on B200

**H16 Gluon is unregistered. H128 CuTe remains on hold for general serving.** The H128 CuTe and adaptive H16 Gluon implementations pass the captured-workload oracles but fail a legal, nearly cancelling input. With Q amplitude 0.5, a key difference of 2⁻⁹ and alternating values of ±1, the canonical per-row FP32 reference rounds to 0.000030517578125. Both implementations return zero on B200. The following latency numbers apply to their measured input distributions.

On those inputs, persistent H128 CuTe reduced launch-weighted latency across the captured DP8 steps from **16.51 to 13.62 µs at small batch** and **103.93 to 84.86 µs at large batch**, relative to the paired two-CTA implementation. It was the fastest registered backend on all 16 DP8 steps. The active B200 database contains **10,521 decode/verify rows**. On TP8, the fastest remaining measured implementation at each captured step averaged 12.59 µs small and 181.16 µs large. The withdrawn adaptive H16 Gluon measured 11.67 and 153.88 µs on those fixtures. [Historical comparisons](evidence/stream-final/workload-final.csv) · [Active choices on all 34 steps](evidence/stream-final/sim-active.csv)

## Numerical qualification

The reference gathers valid tokens in selection order, applies FP32 QK, softmax and PV per row with TF32 disabled, then rounds the output to BF16. It allows up to 6% relative L2 error per nonzero head. H128 CuTe and adaptive H16 Gluon both returned zero for the alternating-sign input above at 9 and 72 rows. The previous H128 two-CTA backend, Triton and split decode also failed that input. A wider H128 FP32 residual still missed by 9.375% at Q amplitude 0.5. Recomputing probabilities and accumulating PV in FP64 restored the alternating-sign case within 1.6%, but failed when all positive values preceded the negative values. At H128 and Q = 2⁻⁵, the FP64 result was 1.90735×10⁻⁶ and the specified FP32 result was 1.19209×10⁻⁷. The reference reduction order matters at this scale. [Signed-input results](evidence/stream-final/cancellation.csv)

The fifth H16 freeze, `h16_compensated_replay` (kernel `827d696f`, manifest `4307f845`), passed the full 2,048-token cancellation suite, independent graph and unit-normal checks, and 12/12 vLLM-image smoke cases. With alternating pages set to −1, 1,024 valid tokens remain. Grouping the positive values first then gave host per-head errors of **37.5% and 25%** at Q amplitudes 2⁻⁵ and 2⁻⁹. In the CUDA 13.0 vLLM profiler image the same two inputs failed by **100% and 50%**. All 11 manifest entries verified. Independent B200 tests of all nine frozen Gluon H16 artifacts found eight failures on the original alternating-sign case and one on the padded case. Commit 4db1f352 disables H16 Gluon at dispatch and before profiler allocation. Commit 15f10986 removes its 1,503 active rows. The earlier data remain available in commit ca8c733e. [All nine artifact hashes and failures](evidence/stream-final/h16-withdrawal.txt) The registrar reproduced the failure directly from the frozen bytes with `PYTHONPATH=. python tools/msa2-attn/decode/check_freeze.py ../m4-explore/x-gluon-dec/frozen/h16_compensated_replay --cancellation` on a pooled B200. [Successor freeze](../../../../m4-explore/x-gluon-dec/frozen/h16_compensated_replay/READY) · [Qualification record](evidence/stream-final/qualification.json)

A CUDA Graph control on B200 reproduced those same padded H16 errors using FP32 PyTorch operators. Stable compaction followed by an FP32 graph captured at the exact valid-token count matched the reference on all 48 controls across H16 and H128, including causal and empty rows. A second graph computed the valid-token count and selected the output on device. It also matched all 48 controls with changed inputs between replays. This prototype evaluates all four candidate lengths (0, 1,024, 2,032 and 2,048). On a bounded H128 query row the four-length graph cost 286.75 µs with all pages selected and 294.91 µs with alternating padding (median of 11 CUDA-event samples, 256 MiB displacement per sample). A production path still needs efficient conditional execution and coverage of arbitrary valid lengths. [Control implementation](cancellation_control.py) · [Outputs](evidence/stream-final/cancellation-graph.csv)

## Workload results

Each row below is one captured AgentX or TraceLab v3.1 rank-step. Each request has nine causal verification rows. The replay preserves every request length and uses independently backed physical pages. Page selection and tensor values are synthetic. The context labels are target means in Ki tokens. Selected step means differ from the target by at most 0.25%. Timings are the median of three cold CUPTI captures of the complete call, including any merge, with 256 MiB displaced before each timed iteration. The flat control directly measures the deduplicated input bytes and BF16 output bytes of that fixture. The regime averages use launch-count weights renormalized over the captured steps. [Fixture](evidence/workload-step-inputs.json) · [Flat controls](evidence/workload-flat-controls.csv)

| Deployment | Requests ×9 @ mean context | Prior backend, µs | Candidate, µs | Flat, µs |
|---|---|---:|---:|---:|
| DP8 H128 | 1 @ 186K | 16.39 | **13.46** | 3.31 |
| | 1 @ 96K | 16.18 | **13.31** | 3.26 |
| | 2 @ 162K | 17.83 | **14.81** | 4.02 |
| | 81 @ 118K | 148.12 | **121.33** | 51.01 |
| | 99 @ 147K | 187.55 | **153.51** | 62.91 |
| | 34 @ 150K | 78.31 | **63.21** | 23.67 |
| | 29 @ 161K | 64.80 | **52.18** | 20.68 |
| TP8 H16 | 5 @ 163K | 15.65 | **12.70** | 5.79 |
| | 2 @ 168K | 12.26 | **10.93** | 3.96 |
| | 10 @ 154K | 24.64 | 15.24 | 8.76 |
| | 200 @ 161K | 159.43 | **152.96** | 117.85 |
| | 196 @ 123K | 147.29 | **141.96** | 108.49 |
| | 273 @ 151K | 210.08 | **202.93** | 159.93 |

DP8 compares the paired prior CuTe release with the new CuTe release. TP8 compares Gluon v4 with the adaptive freeze on the same fixture. Bold entries won the historical four-backend comparison. H16 Gluon times describe the withdrawn implementation. At 10 @ 154K, H16 CuTe took 14.93 µs. Including the withdrawn adaptive candidate, the fastest implementation at each small TP8 point averaged 11.61 µs. [DP8 repeats](evidence/stream-final/dp-tail-raw.csv) · [TP8 repeats](evidence/stream-final/tp-adaptive-raw.csv)

### Sensitivity to KV values and simulator coordinates

A second page permutation used seed 1729. For each workload step, the bounded and unit-normal KV tests reused the same query, causal positions and physical placement. The B200 launch-weighted H128 CuTe times were 13.46/13.75 µs small and 84.06/84.26 µs large for bounded/normal values. H16 adaptive Gluon measured 11.77/11.76 and 154.37/154.20 µs. H16 CuTe’s guarded path was more sensitive, rising from 180.44 to 343.72 µs on the large workloads. Each input passed an all-row oracle check before timing. [Paired inputs and repeats](evidence/stream-final/input-sensitivity.csv)

Before withdrawal, the Rust simulator evaluated every representative coordinate with each backend separately and with best-of-four dispatch. After withdrawal we repeated the cache evaluations with the three active H16 candidates and four H128 candidates. At TP8 200 @ 161K the resulting estimate is 173.63 µs against 179.21 µs measured on the captured step. All exact control points matched the DB, and all 34 query points had in-grid coverage. We also measured the 136 rectangular profiler coordinates directly in the vLLM image. At 81 @ 118K, the interpolated minimum was 141.37 µs, the directly profiled rectangular minimum was 137.20 µs, and the captured heterogeneous step measured 121.33 µs. At 99 @ 147K these were 170.81/173.00/153.51 µs. Before withdrawal, at TP8 200 @ 161K they were 146.06/151.49/152.96 µs. The profiler uses uniform lengths and a 1 GiB synthetic cache cap. The captured-step measurements use the individual lengths and full independent allocations. [Cache evaluations](evidence/stream-final/sim-workload.csv) · [Direct rectangular controls](evidence/stream-final/rectangular-controls.csv)

## Where H128 time went

The producer loads each selected 4 KiB page into a single SW64 shared-memory ring. QK and PV consume the same tile. The small-batch path splits over selected pages, writes unnormalized FP32 partials and merges them on device. Coalesced quartet stores avoid the shared-memory transpose for four- and eight-way splits. The large-batch path retains TMEM across rows and stages the next query and page map while the current row finishes. Two E4M3 probability planes passed the original signed-value tests. At sufficiently small score differences the two planes encode identical weights. [CuTe implementation](../../../profiling/runners/attention/sparse_shared_kv_cute_stream/__init__.py) · [PTX generator](../../../profiling/runners/attention/sparse_shared_kv_cute_stream/ptx.py)

At 1 @ 186K, setup and page mapping took 3.98 µs, the page-only ring reached 5.91 µs, and the main kernel took 10.43 µs. The eight-way reduction brought the ladder to 13.51 µs. At S4 the page-ring rung took 103.66 µs against 163.38 µs for the prior dual K/V loader. Consumer synchronization, QK, softmax plus probability encoding, PV plus rescale, and the output epilogue added 1.45, 8.53, 42.88, 17.37 and 16.13 µs respectively. The full rung took 189.66 µs. At a measured 4.168 PFLOP/s, S4’s two-plane products require 92.7 µs of resident-tile MMA throughput. These cumulative ablations retain overlap between the warp roles. [Signed ledger and hardware counters](LEDGER.md) · [Per-warp IKET ranges](evidence/stream-final/h128-stream-iket.csv)

At 99 @ 147K, 891 rows fill six waves on 148 SMs and leave three rows. Splitting those three rows eight ways cut the complete call from 164.81 to 153.51 µs. At 34 @ 150K the final ten rows benefited similarly, from 73.33 to 63.21 µs. The final reducer added 3.11 and 3.19 µs in the respective ladders. At 36 @ 118K the four-way tail reduced 73.56 to 66.75 µs. Only these three captured DP8 steps used a split final wave. [Final-wave ledger](evidence/stream-final/tail-ledger.csv) · [IKET](evidence/stream-final/tail-iket.csv)

## Continuity and random-page bandwidth

| 128K, nine rows per request | Direct flat, µs | Prior same backend, µs | Candidate, µs |
|---|---:|---:|---:|
| S1 · 16 requests, H16 Gluon | 12.25 | 26.44 | 17.67 |
| S2 · 4 requests, H128 CuTe | 5.43 | 21.64 | 18.10 |
| S3 · 128 requests, H16 Gluon | 77.19 | 103.63 | 100.42 |
| S4 · 128 requests, H128 CuTe | 82.66 | 229.86 | 189.65 |

At 256K, H128 CuTe took **52.65 / 98.25 / 190.14 / 381.73 µs** for 32 / 64 / 128 / 256 requests. At 256 requests, the prior kernel’s three captures ranged from 449.61 to 492.94 µs, versus 379.40 to 394.65 µs for the release. The uniform eight-request case is a remaining regression. Across 64K–512K the release measured 23.66–23.93 µs against 22.63–22.97 µs previously. Four- and eight-way splits at 72 rows were slower than two-way splits. [H128 continuity](evidence/stream-final/h128-stream.csv) · [H16 frozen table](../../../../m4-explore/x-gluon-dec/frozen/h16_compensated_adaptive/table.csv)

For 4 GiB of unique 4 KiB pages, flat, indexed-sequential and indexed-random reads took **569.49 / 572.26 / 593.22 µs**. Random placement sustained **7.24 TB/s** and added **3.66%** at fixed indexed launch geometry. At the S3 union of 135,856 pages, the same controls took 76.04 / 77.54 / 80.54 µs, a 3.87% placement penalty and 6.91 TB/s for random pages. A second permutation reproduced both results. The checksum covered every word. By comparison, the retired FlashMLA loader found 20.97 µs for its production ring/TMEM configuration, 27.97 µs for per-tile lookups, and 19.35 µs for its two swizzled copies on its S4 loader ladder. Those changes interacted with computation in the complete kernel. [Unique-page study and NCU](page-floor-study/RESULTS.md) · [Retired loader ledger](../../../../m4-explore/x-flashmla-dec/ledger)

## Registration and qualification

| Registered backend | Heads per rank | B200 rows, widths 1–9 | Release and data |
|---|---|---:|---|
| split_decode | 16, 128 | 3,006 | Existing native kernel. Completed grid in 4882ba70. |
| triton | 16, 128 | 3,006 | Existing Triton kernel. Completed grid in 4882ba70. |
| cute_paged_decode | 16, 128 | 3,006 | H128 single stream 67e3faab and final-wave split d5c78147. H16 fill 9886dd16, H128 fill e7167286. |
| gluon_paged_tcgen05 | 128 | 1,503 | H128 v4, including secondary widths in 78899146. H16 withdrawn in 4db1f352 and 15f10986. |

The registrar verified the manifests for single-buffer, balanced, page-mask and adaptive H16 freezes. Each passed the original independent oracle suite and 12 vLLM-image smoke cases. The explorer subsequently marked all four READY files on hold for unrestricted serving. The adaptive kernel SHA-256 is `f8a6930b86c36aec74c84382a7a62cd09c74fb72035e891813d4e87ee44a2637`. Its manifest SHA-256 is `e51b0738c1f885ff5f6b324005a1ca7d44629a590e7aa8e000825f4bb2bfcc99`. The historical module at commit 42bf249f matched that frozen file byte for byte. H128’s final PTX template SHA-256 is `b3738c3ba5469c426445c1f3a7105bb441f36de3c82bcf8a0edcfb563fdf79df`. The qualification record includes hashes of the generator, dispatcher and other source files. [H16 freeze](../../../../m4-explore/x-gluon-dec/frozen/h16_compensated_adaptive/READY) · [Qualification record](evidence/stream-final/qualification.json)

H128 passed full-row, full-head FP32 comparisons on all 16 workload steps, plus signed cancellation, empty and singleton rows, causal tails and graph replay with changed metadata. The final-wave gate also changed the page table, request IDs, query and KV, and included duplicate selected tail pages. The registered image passed 12 general smoke cases and 12 targeted final-wave cases. The H128 main and reducers, its four- and eight-way final-wave variants, and the frozen H16 specializations compiled for SM100a and SM103a. Execution used B200. [Final-wave oracle](evidence/stream-final/tail-oracle.txt)

Every DB update used `launcher kernel-profile merge-db`. Before withdrawal, the audit compared all 12,024 measured semantic keys against the Rust decode/verify grid. After withdrawal it verified all 10,521 surviving decode/verify rows, 324 prefill rows and their run provenance against the previous file. There are zero B300 rows. The 1,503 H128 CuTe keys were measured at 67e3faab. None selects the final-wave path on B200, and all 207 distinct geometries emit identical PTX instruction sequences at d5c78147. Of the 2,997 measurements recorded before source stamping, 2,826 remain in the current DB with SQL hash `unknown`. Their source archive, per-key times and run identifiers were independently reconciled. [Per-geometry hashes](evidence/stream-final/h128-grid-instructions.csv) · [Stamped fills](evidence/b200-stamped-fills.json) · [Earlier provenance](evidence/b200-fill-provenance.json)

B300 work was checked on CPU against the current Rust grid. After H16 Gluon withdrawal, the pilot has 42 specs, the complete grid has 10,521, and the workload file contains 118 representative profiler coordinates. For a future authorized B300 allocation, the pilot entry point in the profiler image is `VIBESIM_PROFILE_RUNTIME=in-image python3 -m profiling fill --work tools/msa2-attn/decode/work/b300-pilot.json --db /path/to/b300-rows --output-dir /path/to/pilot-report`. The full-grid JSON is gzip-compressed. [B300 work files](work)

For further H128 work, the measured opportunities are the 3.09 µs split reduction at 1 @ 186K and the 42.88 µs softmax and probability-encoding increment at S4. The signed-cancellation cases provide a regression test for changes to either path.
