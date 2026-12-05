2026-12-04 23:06 PST. Complete: 486 distinct 3h runs; 114 matched mbt/SRPT points and 24 pairs; 286/384 primary capacity cells simulated, 98 pruned. AgentX g4 c256 mbt1024 SRPT reaches 694.9 output tok/s/GPU (0.752 req/s/GPU); v3.1 g4 c400 mbt1024 FIFO reaches 628.5 (0.657 req/s/GPU). Both use 0 GB DRAM + 16 TB SSD. Report: FINAL.md. Full CSV: logs/20261204_tiered_trace/all_points.csv. All CPU/preset and analysis audits passed; peak 20 sims, free memory sampled >=436 GiB in scheduler sweep. Sparse host-offload excluded.

2026-12-04 22:59 PST. Full matched TP8 budget grid (18/18), all 96 DP8 capacity checks and the owner off sweeps completed. CPU scheduler continues with DP8 budget and SRPT; up to 20 independent sims. cells.csv now includes completion-cohort logical tok/s/GPU, req/s/GPU, 1000/TPOT p90 and TTFT mean/p90, plus per-rank time diagnostics.

2026-12-04 22:54 PST. At fixed tier and SRPT off, g4 mbt8192->1024 moves AgentX c256 from 358.5 to 649.1 output tok/s/GPU (TTFT p50 51.8->21.5s) and v3.1 c400 from 511.7 to 628.5 (42.9->28.8s). Both now pass the overload gates. All 18 TP8 matched mbt-off cases including 16384 completed. The 8192-token baseline capacity report is at logs/20261204_tiered_trace/capacity-report.md.

2026-12-04 22:50 PST. Matched AgentX g8 c128 (0 DRAM, 4 TB SSD, identical to 16 TB): mbt 8192->1024 increased output 352.77->454.19 and per-user speed 15.65->36.81 tok/s. Mean/p90 step 168.48/526.73->104.16/117.77 ms; completed-request TTFT p90 2.65->5.95 s. TP8 16K default row-all-gather lacks 3 B200 rows; matched budget series uses measured vllm_pynccl at all three budgets (0/5863 shapes missing). Original native 4K/8K controls retained.

2026-12-04 22:42 PST. Capacity grid finished; 144/144 coarse cells measured. Step 6 scheduler sweep uses up to 20 CPU sims and a 200 GiB free-memory floor. AgentX g8 c128, DRAM 0 + SSD 16 TB, mbt8192: 168.48/526.73 ms mean/p90 step, 38.27% steps prefill, 1.67/8 ranks on prefill-bearing steps, mean slowest-minus-average prefill core 54.99 ms. SRPT worker wiring at baa71d2f.

2026-12-04 22:42 PST. Tiered prefix study: 292 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1,coarse2,coarse3,fine0,fine1,fine2,fine3. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:36 PST. Tiered prefix study: 290 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1,coarse2,coarse3,fine0,fine1,fine2,fine3. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:35 PST. Tiered prefix study: 288 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1,coarse2,coarse3,fine0,fine1,fine2. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:31 PST. Tiered prefix study: 223 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1,coarse2,coarse3,fine0,fine1. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:27 PST. Tiered prefix study: 169 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1,coarse2,coarse3,fine0. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:24 PST. Tiered prefix study: 133 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1,coarse2,coarse3. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:21 PST. Tiered prefix study: 97 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1,coarse2. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:19 PST. Tiered prefix study: 95 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse1. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:14 PST. Tiered prefix study: 57 completed runs, metrics.csv and decode_batch.csv refreshed. Grid waves launched: coarse0,coarse1. Per-GPU DRAM 0/150/300/600 GB, per-node SSD 0/4/16/64 TB; 80 GB/s aggregate node SSD read bandwidth. All simulations CPU only.

2026-12-04 22:07 PST. All four v3.1 c50 tier runs and their no-tier controls finished. TP8 output rose from 38.53 to 123.98 tok/s/GPU. TP8 prompt shares were 73.12% HBM, 25.13% DRAM, 0.30% SSD and 1.46% computed. All-source read event service times reproduce final loaded-token counters. The c50 points pass the escalation gates.

2026-12-04 22:00 PST. Round two: merged lane tips to 92ac9734, ported the existing GLM speculative-worker prefix tier wiring. Using 150 GB DRAM at 50 GB/s and 8000 GB SSD at 10 GB/s per GPU. Host available memory at launch: 1780 GiB. Preparing eight lowest-load runs and eight new no-tier controls to isolate timing refreshes. GLM sparse active-KV tables are model specific.

2026-12-04 21:53 PST. Complete. All 42 three-hour CPU simulations reached their time limit. The 60–180 min report covers 6,632,855 iterations. AgentX c64 owner g8 reached 251.0 tok/s/GPU versus TP8 at 58.5, with TTFT p90 of 1.70 s versus 155.69 s. In the 1000 GB KV control TP8 reached 323.5 tok/s/GPU. See FINAL.md and logs/20261204_full_trace/metrics.csv.

2026-12-04 21:50 PT. Integrated the published H16 replay grid (1,503 rows). Verified refresh against the old grid; zero unresolved conflicts. Final commit 31cd74c1 passed the release build and CPU gate (6,366 Python and 2,010 Rust). All 14 TP8 runs are being regenerated.

2026-12-04 21:39 PT. Restored all 2,145,122 capped waits; 26,054,024 AgentX rounds verified. Post-idle-cap gate passed (6357 Python, 2010 Rust). All three owner g4 v3.1 runs reached 180 min. DP8 and owner sweep running; TP8 will use the requalified H16 replay rows when published.

2026-12-04 21:34 PT. Full trace: merged latest lanes and passed CPU gate. Restoring recorded AgentX waits, rebuilding with runtime idle caps, and preparing 42 runs.

# MiniMax-M4 integration

2026-12-04 20:31 PT. Complete. See FINAL.md for all 26 B200 iterations, the five-way attention selections, modelled communication, and exact source cutoffs. The release build and CPU gate passed (6,357 Python, 2,008 Rust). B200 has 29 unmeasured MNNVL keys for owner g4 and 2,520 supplemental attention keys. All 25,817 B300 work keys are unique. Both work sets reproduce byte for byte.

2026-12-04 20:24 PT. The integrator has merged all 540 fused indexer rows, the final-anchor FA4 measurements for H16 and H128 (621 rows), all 315 centered native H16 prefill rows, and the 1,503-row H16 page-mask Gluon release. The remaining default-grid gap is 29 TP4 MNNVL measurements. H128 CuTe is refreshing in the registrar; the first 495 rows passed its image check.

2026-12-04 20:09 PT. On all four layouts, the full five-candidate prefill and five-candidate decode sets are now priced. All 1,287 TileLang rows and all 315 remeasured H16 FA4 rows match their source run keys. All four ag_rs configurations also run. Fused indexer canonical measurement and the 76 remaining H128 FA4 replay rows are running in the shared pool.

2026-12-04 19:57 PT. All four layouts have run through timing-predict and Analyzer. Owner g4 target-only decode is 17.72 ms for 16 requests. With measured TP4 NCCL draft reductions, g4 verification is 36.00 ms for the 16-request case. The 29 MNNVL measurements remain queued. The H16 guarded prefill release is merged. Its new FA4 counterpart is being remeasured on H16 before the final comparison.

2026-12-04 19:30 PT. The complete H16 FA4 grid (315 B200 rows) passed its FP32 checks and is in the integration DB. The normal timing-predict launcher and Analyzer now cover 15 iterations across TP8, DP8 and owner g8, including target-only decode at 16.13, 18.92 and 17.37 ms for 16 requests at 128 Ki tokens. The combined CPU gate passed 6354 Python and 2008 Rust tests. TileLang and owner g4 fills continue through the shared pool.

2026-12-04 19:23 PT. The merged tree prices DSpark verification, mixed batches and prefill on TP8, DP8 and owner g8. Owner g4 still needs single-GPU draft/GEMM data and 29 small-message MNNVL all-reduces. The latter are queued through run8. A measured four-rank NCCL implementation is available as an explicit comparison. The first single-GPU pool pass filled the target-only compression grid. The CPU gate and the remaining fills are running.

The combined profile DB includes 55 patched MegaMoE rows, 93 owner communication rows and 272 owner GEMM rows. Three communication keys were repeat measurements. Both measurements and both run keys are recorded in tools/m4/parallel_comm_repeats.json. All published semantic merges report zero unresolved conflicts.
