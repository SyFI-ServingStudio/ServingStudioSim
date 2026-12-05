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
