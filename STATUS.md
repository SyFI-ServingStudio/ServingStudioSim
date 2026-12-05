# m4-attn status

- 2026-12-04 20:37 PST — Final B200 H16 R2048/131072 prefix: host 144.57 → 121.93 µs, fixed profiler image 141.97 → 119.67 µs. Measured time reductions over each workload top ten (small/large/thrash): TP8 18.06%/17.75%/17.71%, DP8 9.56%/9.65%/9.95%. 60/60 buckets improved; exact signed ladders, profiler coverage, remaining exceptional latency and B300 work paths are in FINAL.md.

- 2026-12-04 20:37 PST — All five inherited prefill comparator rectangles now use at least 256 MiB displacement. Refreshed 1,548 B200 rows in a81229e8, verified the 1,287 remaining measures and SQLite integrity via canonical merges.

- 2026-12-04 20:30 PST — Canonical H16 data refresh complete at 68f8e936. All 315 measured rows passed, zero outliers or conflicts; 2,520 other measurements preserved.

- 2026-12-04 20:27 PST — The H16 tile mask summary plus cancellation-resistant replay passed the original pinned cuBLAS oracle and the independent centered FP32 oracle on ±448, exact empty/singleton and all widths. Both SM builds passed; all 30 workload and 24 continuity A/B pairs beat the handoff. Source 2da3ef2b.

- 2026-12-04 20:25 PST — The per-row tile mask summary passed all 30 exact pinned-image comparisons against 01653ec2. It lowers count-weighted time by a further 3.05% small, 2.86% large, and 2.60% thrash. The headline pair is 122.90 → 119.36 µs. One small continuity point (512/459264 end) rose 41.01 → 41.14 µs against that intermediate source. Full original-handoff comparison, expanded future-page check, ledgers and canonical 315-row refresh are next.

- 2026-12-04 20:23 PST — Canonical H16 data refresh complete at 52c2faf6. All 315 measured rows passed, zero outliers or conflicts; 2,520 other measurements preserved.

- 2026-12-04 20:20 PST — The H16 cancellation-resistant path passed the original pinned cuBLAS oracle and the independent centered FP32 oracle on ±448, exact empty/singleton and all widths. Both SM builds passed; all 30 workload and 24 continuity A/B pairs beat the handoff. Source 01653ec2.

- 2026-12-04 20:17 PST — H128 final-anchor panel8 refresh completed: all 306 B200 specs, zero outliers or canonical merge conflicts, and all 2,529 other measurements verified. Data a6ebe5b1. All 30 workload medians independently measured in the vLLM image.

- 2026-12-04 20:13 PST — Selected the H16 exceptional path that bounds actual selected K magnitudes when the cheap query bound is inconclusive. The replay accumulates QK and centers in FP64 before FP32 softmax/PV. On the same ±448 fixture its worst head is 0.002% from centered FP64, 4.19% from pinned default cuBLAS, 14.48% from the cancellation-sensitive host default. At Q×2 on 512/65536 the actual-page bound costs 119–120 µs versus ~6 ms for unconditional ordered replay; pinned ordinary 8093/96240 is 456.97 µs. Both SM builds passed. Panel8 source 5082c403 passes independent image validation; all 30 DP8 buckets improved over the handoff (small/large/thrash -9.56/-9.65/-9.95%).

- 2026-12-04 20:10 PST — H128 final-anchor panel8 passed our fixed image oracle, original default-cuBLAS and ordered maximum finite checks, exact empty/single output, both SM builds and public short/long CLI smoke. All 33 copied files match. Registered source 5082c403; B200 rows are staged separately.

- 2026-12-04 20:10 PST — Published all 306 warp-exp replay B200 rows in c44bbafe, zero conflicts and zero outliers. Independently checked the 2,529 preserved entries and database integrity.

- 2026-12-04 20:05 PST — New H128 READY msa2_fa4_final_anchor_panel8 detected. Independently verified its manifest 176047619f525170dab46cd67f5afa1db59b407926262168731360ea9f82d92c and all 33 payloads; READY SHA256 4ae1912a0f348009715a611479c5dd5ed5d0d50c85e0d7ee9d8fb71d158c7ef9. The registrar will finish the previous release's last 76 rows before switching its source, then independently repeat pinned oracle, two-point CLI smoke, all 30 workloads and full B200 grid.

- 2026-12-04 19:55 PST — H128 refill completed the first 230/306 measured B200 rows before the shared step's time limit. The staged DB is intact (zero outliers). One continuation is waiting through run1 for the remaining 76 rows, followed by same-GPU comparisons of a cancellation-resistant H16 exceptional path.

- 2026-12-04 19:51 PST — Pinned-image, all-row A/B on the 30 DP8 workload medians: elected → warp-exp replay, 30/30 faster. For the selected ten buckets the count-weighted means (µs) are 953.83 → 868.82 small, 753.47 → 685.69 large, and 1112.35 → 1014.61 thrash. Both signed maximum-offset checks pass the default H128 cuBLAS reference at 2.14%. Full four-shard DB refresh is running through the pool.

- 2026-12-04 19:48 PST — Accepted msa2_fa4_warp_exp_replay after independent pinned-vLLM oracle, SM100a/SM103a compilation, and two public CLI smoke specs. All 27 payload hashes match. Source 9964e792. The full 306-row B200 fill is staged separately.

- 2026-12-04 19:48 PST — Published all 315 guarded H16 B200 rows in 18de780e with canonical merge-db (0 conflicts, 2,520 other rows preserved). Paired host headline 144.46 → 126.28 µs, pinned vLLM 141.60 → 123.03 µs. Small/large/thrash aggregate reductions 15.50%/15.31%/15.55%. No rows in the 30 synthetic workload medians triggered replay.

- 2026-12-04 19:46 PST — Final guarded H16 kernel passed the pinned-image oracle, both SM builds, 30/30 workload and 24/24 continuity pairs. All pairs beat e9c4aa9c. Source 66e4d88d, staged refresh of the 315 H16 B200 rows follows.

- 2026-12-04 19:45 PST — The H128 warp-exp replay package passed both the original default-cuBLAS and ordered FP32 oracle in CuTe 4.8.0/Torch 2.14.0, including ±448 (2.14% max per-head error), exact singleton/empty outputs and seven context widths; both architecture builds passed. The first in-image public CLI attempt encountered its idle-device selector in the UUID-only container, so retrying with the pool device explicitly selected using the standard host CLI + pinned image.

- 2026-12-04 19:42 PST — Final CPU regression gate passed 6,298 tests, with 79 skipped. The conservative H16 guard builds on sm_100a and sm_103a. The public cache probe can now regenerate the 210-spec workload B300 work file directly from the published exact coordinates; its parsed configurations match the prepared work file.

- 2026-12-04 19:35 PST — On the identical +448 H16 fixture and GPU, the two cuBLAS FP32 references select different SGEMMs and differ by 15.28%; explicit sequential FP32 and both kernel binaries agree across environments. The ordered repair matches host cuBLAS within 0.067%, pinned cuBLAS differs from centered FP64 by 4.19%. The extreme-fixture gate now specifies the FP32 FMA order; ordinary workloads retain independent GEMM references and the same 6% per-head tolerance. Retrying H128 in the pinned image with a service scoped to this pool step; the allocation-wide service exited with another step.

- 2026-12-04 19:26 PST — The first H16 ordered-FMA repair reduces the ±448 host-oracle error to 0.067% and preserves exact singleton and empty rows. It still shows 15.3% error in the pinned image. A same-input comparison of PyTorch FP32, explicit sequential FP32, centered FP64 and both kernel outputs is queued to isolate the discrepancy. The H128 image check also needs a retry after a container EOF before it emitted an oracle result; the previous FA4 DB remains live.

- 2026-12-04 19:21 PST — Detected H128 msa2_fa4_warp_exp_replay/READY and independently verified SHA256SUMS digest e5f5b77f60daabea227cca1c5f5b3a51ee6bf73bcc729323865571cac230be50 plus all 27 payloads. Staged its third PTX template alongside the long and short templates. Oracle, public CLI smoke and workload checks will use the pinned vLLM image.

- 2026-12-04 19:17 PST — Independently reproduced the FA4 owner’s extreme common-offset case at ±448 in the first 64 E4M3 channels. H16 handoff and 1616eb29 both reach 13.6% per-head error versus the contracted FP32 oracle; H128 early-Q reaches 15.0% and misses exact singleton output. All 60 ordinary workload checks passed. Implemented an H16 exceptional-row fallback with ordered FP32 FMAs, compiled it and queued correctness/performance gates. Treat 1616eb29/357b89fc as provisional. Awaiting the H128 owner’s validated READY.

- 2026-12-04 19:11 PST — Refreshed all 315 H16 native B200 rows in data-only commit 357b89fc. The canonical merge inserted 315 rows with zero conflicts; the remaining 2,520 measurements and SQLite integrity check passed. The host continuity headline is 144.41 → 123.65 µs. H128 early-Q remains registered from b23c007d/7cf81007. No subsequent READY yet.

- 2026-12-04 19:09 PST — Committed H16 kernel and matching ablation code at 1616eb29; benchmark harness is 228536f2. Same-image R2048/128Ki prefix 141.69 → 120.81 µs, 24/24 continuity wins. In the pinned image the QK-to-FP8-P increment fell 46.40 → 25.97 µs at that headline and 181.97 → 100.75 µs at 8093/96240. The exact gather envelopes were 80.7 and 301.87 µs, respectively.

- 2026-12-04 19:08 PST — Final H16 source in the profiler image: all 30 exact workload buckets faster than e9c4aa9c, with both outputs checked for every head and row. Top-ten count-weighted means (µs): small 501.20 → 416.33 (−16.93%), large 349.42 → 290.89 (−16.75%), thrash 518.16 → 429.78 (−17.06%). The primary 8093/96240 cell fell from 544.41 to 450.77. Host SASS changed from 24 to 2 static reciprocal instructions; both versions have 18 static exponent instructions.

- 2026-12-04 19:02 PST — Selected the early cross-warp decision and one reciprocal per head after paired checks in both runtimes. In the fixed profiler image it took 450.03 µs at 8093/96240, 357.14 µs at 6365/92668 and 120.78 µs at 2048 rows on a 131072 prefix. Each of the six candidates in the comparison passed signed-offset and all-row/head tests. The 30 exact workload medians, both 12-point continuity grids and additive image ladders are being repeated for the selected source.

- 2026-12-04 19:00 PST — On the top TP8 bucket the host build exposed 86.7 µs between P publication and the runtime-gated PV output. Computing the shared rescale decision before the exponentials restored overlap; that interval fell to about 37 µs. Hoisting the shared reciprocal then lowered the full kernel to 457.40 µs, against 496.90 µs for the previous host integration. Pinned-image A/B is running. The H128 owner is investigating an adversarial extreme-offset case and has held the next freeze.

- 2026-12-04 18:54 PST — All 30 exact TP8 workload medians improved in the pinned profiler image. Count-weighted B200 timing over each top ten: small 501.16 → 441.03 µs (−12.00%), large 349.65 → 307.91 (−11.94%), thrash 518.46 → 457.04 (−11.84%). Small 8093/96240: 543.70 → 475.29 µs; large 6365/92668: 430.97 → 376.79 µs. Both revisions passed every head of every row.

- 2026-12-04 18:53 PST — Pool 26889 resumed. In the pinned vLLM profiler image, the paired H16 R2048/131072-prefix median fell from 142.03 to 124.48 µs (12.36%). Both revisions passed the FP32 oracle for every row/head (maximum relative error 2.03%). The new kernel also passed both signed common-offset cases, all seven context widths and both architecture builds. The 30 workload medians are next in the same single-GPU batch.

- 2026-12-04 18:11 PST — Compared the e9c4aa9c and 7cf81007 DBs on the exact workload medians with the Rust best-backend selector. For the ten representative DP8 buckets, the count-weighted mean fell from 1002.21 to 982.18 µs in small (2.00%), 784.17 to 768.29 µs in large (2.03%), and 1171.11 to 1148.76 µs in thrash (1.91%). These are simulator interpolations on the B200 grids, weighted only over those ten buckets. Direct paired timings follow through the pool.

- 2026-12-04 18:00 PST — Checked all 210 applicable backend × workload-median combinations through the Rust cost cache; each has interpolated or exact B200 coverage. The 60 medians comprise 10 each for small/large/thrash TP8 and DP8. Also prepared the corresponding 210-spec B300 work file, alongside the existing canonical grids. The paired B200 harness now checks both outputs against FP32 on every row and head.

- 2026-12-04 17:51 PST — Re-ranked from the workload lane. Small TP8 first four buckets (80.4% of prefill attention time) are 8,093 rows at end contexts 96,240, 170,148, 48,936 and 24,549. Large TP8 leads with 6,365/92,668 (20.8%), 6,311/47,683 (17.2%) and 6,455/169,560 (13.1%). Recovered exact token medians from the original Parquet with the workload bucketing SQL. Acceptance now measures all ten prefill buckets in each deployment/regime (including thrash as an appendix) and adds a ladder at 8,093/96,240. Keeping the original 12-point grids and R2048/131072-prefix headline. S1–S4 remain the decode lane’s continuity series (17.09, 21.55, 103–104, 229.79 µs in its original handoff).

- 2026-12-04 17:30 PST — The single-GPU pool renewal is queued while the coordinator’s eight-GPU allocation runs. H16 validation is already waiting through run1. Both Triton versions compiled the selected Gluon source for both architectures. All 684 Rust timing tests passed (4 ignored); the all-row batched oracle reproduces the scalar FP32 oracle on CPU (largest per-head discrepancy 1.4e-6).

- 2026-12-04 17:08 PST — H128 early-Q data committed at 7cf81007. The merge replaced all 306 H128 FA4 rows, verified zero outliers/conflicts and preserved all 2,529 other measurements. CPU regressions: 653 passed, 2 skipped, 6 deselected. Final H16 image check is waiting for the renewed pool.

- 2026-12-04 17:05 PST — Coordinator pool-only rule received. Checked squeue and sacct. My sole standalone job 26921 had already completed in 33 s. No cancelled or pending m4-attn jobs. H128 early-Q READY/manifest and all 11 payloads verified. Image oracle passed seven widths, short/long CLI smoke passed, and both architectures compiled. Code b23c007d. The 306 B200 rows are being regenerated in restartable pieces through run1. H16 async Q, shared PV-completion/page-free barrier and 16x64b score loads reached 124.94 µs against 144.27 µs; final two-runtime validation in progress.

- 2026-12-04 16:54 PST — B200 at R2048/131072 prefix: cold exact gather 80.78 µs, original production 144.34 µs. A per-head reference with register-local partial denominators and one end reduction took 130.77 µs against 144.44 µs in the paired run. Eight softmax warps took 244.53 µs. Splitting QK/PV issuers took 148.87–228.21 µs across 2–4 stages. The four B300 prefill work files match the simulator grid. No FA4 READY.

- 2026-12-04 16:48 PST — Took over clean e9c4aa9c. No new FA4 READY. Reproducing the cold B200 H16 exact-prefix floor and baseline before changing the P publication schedule.
