2026-12-04 21:53 PST. Complete. All 42 three-hour CPU simulations reached their time limit. The 60–180 min report covers 6,632,855 iterations. AgentX c64 owner g8 reached 251.0 tok/s/GPU versus TP8 at 58.5, with TTFT p90 of 1.70 s versus 155.69 s. In the 1000 GB KV control TP8 reached 323.5 tok/s/GPU. See FINAL.md and logs/20261204_full_trace/metrics.csv.

2026-12-04 21:50 PT. Integrated the published H16 replay grid (1,503 rows). Verified refresh against the old grid; zero unresolved conflicts. Final commit 31cd74c1 passed the release build and CPU gate (6,366 Python and 2,010 Rust). All 14 TP8 runs are being regenerated.

2026-12-04 21:43 PT. All 28 H128 runs reached 180 min. DP8 v3.1 admitted maxima 366622 / 464971 / 310567 tokens at c10/c25/c50; all fit 484800. The headline uses the complete, unfiltered trace at every layout. TP8 runs in flight. Checking every steady-window cost-tree root against the five category sums.
