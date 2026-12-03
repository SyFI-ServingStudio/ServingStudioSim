# Sim speed for large PD runs: measurements and fixes (2026-11-28)

Branch `sim-speed-large` (worktree `/raid/kanzhu/ServingStudio/wt-sim-speed-large`, off `pd-cluster` eed93953).
Not merged. Raw material: `wt-sim-speed-large/logs/20261128_18_sim_speed/` (presets, scripts, walls, curve,
batch dumps). Run outputs on pakuchi: `/mnt/storage/kanzhu/vibesim-remote/logs/20261128_18_sim_speed/runs/`.

## Summary

- On the large runs, the sim itself was the bottleneck, not the host. A 48-GPU v3.1 PD run (32P+16D, c2048/8 GPUs = 12,288
  sessions) runs at 7.3x real-time alone on an idle pakuchi. That is 0.73 ms of wall per finished request, against
  0.31 ms for 8 GPUs. Host contention added little on top of that.
- Cause: every iteration of a PD prefill head walked its entire pending queue in the staged-loading pass. It
  popped and re-pushed every request and fully planned a tier read for each one. Per iteration the cost is
  O(pending), and pending grows with sessions when D is the bottleneck. This was ~55% of the sim thread on 32P+16D.
- After 11 commits: **p32d16 2.62x faster** (328 -> 125 s for 2400 s sim; 7.3x -> 19.1x real-time),
  **p16d16 1.41x**, **p4d4 1.44x** (97x -> 140x real-time). Each commit was checked bit-identical on all
  three shapes: every `raw/` parquet/json file plus `summary.json` (minus wall time). Full-length 3.5 h runs are
  bit-identical to the `20261128_17_rerun` outputs. `just test-cpu` is green on HEAD (5926 pytest + 2105 Rust).
- On the host side, the sim loop scales almost linearly on pakuchi up to 160 concurrent runs (median sim wall +9%).
  The part that degrades is the **~26 s startup** spent parsing the 1.5 GB trace CSV in every process: it takes
  ~100 s per run at 160 runs. Pinning each run to a NUMA node helps (-12% batch time at 128 runs).
- Launcher: a new `--order longest-first` flag. Replaying the 17_rerun batch's 593 observed walls, the makespan
  drops 2636 -> 2425 s at P=240 (the lower bound is the longest run) and 3662 -> 2569 s at P=120.

## 1. Measurements (before)

All timings were taken on pakuchi (2x EPYC 9754, 256 cores, SMT off). The only other load was a 16-core VM.
Presets are single-run copies of `20261128_17_rerun/pd_ep4_v31.yaml` at c2048/8 GPUs, 2400 s simulated
(`logs/20261128_18_sim_speed/make_presets.py`). Three sims ran at once. Run-to-run noise is ~5%.

| shape (GPUs, sessions) | wall s | x real-time | finished req | ms / req | iterations* | ms / iteration |
|---|---|---|---|---|---|---|
| p4d4 (8, 2,048)    | 24.6  | 97.5 | 80,211  | 0.307 | 163k | 0.151 |
| p16d16 (32, 8,192)  | 108.7 | 22.1 | 327,873 | 0.331 | 646k | 0.168 |
| p32d16 (48, 12,288) | 328.3 | 7.3  | 447,111 | 0.734 | 605k | 0.542 |

\*All workers' iterations, from cost_log rows x stride 256.

At 48 GPUs the per-request cost is 2.4x and the per-iteration cost 3.6x that of 8 GPUs, with the host idle. In the
17_rerun batch (240 concurrent sims on pakuchi) the same p32d16 c2048 run took 1697 s (7.4x). Contention
was therefore not the main factor for the big runs.

Sim-thread flat profile (perf, 10 s steady window, sim thread = 100%), base:

| p4d4 (8 GPU) | % | p32d16 (48 GPU) | % |
|---|---|---|---|
| Glm53DsaAttnLocalWorklet::eval (top-k list schedule heap) | 16.4 | SipHash of RequestId (RandomState) | 8.4 |
| Cache2DLinear::interpolate_cell | 6.6 | TierChain::lookup | 8.2 |
| KvAccounting::held_while_running | 6.5 | ShortestJobFirst::pop | 6.8 |
| Cache1DLinear::eval | 5.6 | FreshReads::start_staged_reads | 5.5 |
| ShortestJobFirst::remove (O(n) heap rebuild) | 4.7 | DSA eval | 4.8 |
| visit_decode_members (spec completion) | 3.8 | held_while_running | 4.7 |
| CostTree::aggregate | 3.5 | plan_tier_read | 4.6 |
| PpStagePoolController::tick_collect | 2.7 | ShortestJobFirst::push | 4.1 |
| PpPdFlow::tick (inlined, Vec<OrchAction>) | 2.7 | Deadline::take_head | 4.0 |
| accepted_length (2 symbols) | 3.7 | RoundState Vec alloc / survivors / surviving_states | 8.5 |
| | | realloc / _int_free / malloc | 7.4 |

The pending-queue walk was instrumented on p32d16 over the first 1352 s of simulated time
(`fresh_reads.walkstats.rs.txt`). There were 300k staged-loading passes. They walked 170M queued requests:
567 per pass on average, at most 1537. The plans were 86% "read on HBM's queue" (already stopped), 13% "no read"
and 0.07% "SSD read on DRAM's queue". Only 3% of passes ended early with both queues stopped. Every other pass
walked the whole queue.

Is any work O(sessions), O(ranks²) or IO-bound? The O(pending) walk above was the only super-linear term found.
Output writers are not a factor. On p32d16, `PrefixCacheLogger::record` and the other log captures take <0.5% of
the sim thread. The writer threads (prefix-cache events, network log, logger) add 4-10% CPU on *other* cores and
never stalled the sim thread. Raw sizes for a 2400 s p32d16 run: prefix_cache_event 161 MB, gpu_cluster 121 MB,
request_slo 36 MB, cost_log (stride 256) 7.6 MB. I added no output knobs. They would save disk, not wall time.

## 2. What changed (branch `sim-speed-large`)

| commit | change |
|---|---|
| 8272dff1 | Staged loading pass: once HBM's queue stops, the rest of the pass visits the queues in place and fully plans only requests that can still start a read (`Deadline::visit_all_in_order`, `PendingOrderPolicy::visit_in_order`, `TieredPrefixKv::may_plan_dram_read`). Requests are no longer taken out and put back. `ShortestJobFirst` is now a BTreeMap keyed by (work, enqueue seq, id): same pop order, O(log n) keyed removal (`Deadline::promote` used to rebuild the heap for every request that turned overdue), in-order visits. |
| 34f5215e | DSA decode top-k: per-row cost cached by pool count, in-grid lookups only, so flagged lookups still reach `lookup_warnings` each time (proposal B). List-schedule heap on u64 keys (proposal A). |
| 40b10257 | Projected peak computed lazily: marked stale on decode entry/exit and computed before the next read or advance, so a run of entries/exits sorts once (proposal C). |
| 2d1dc6c9 | `held_while_running`: per-token parts whose entry divides the block are summed once per block. |
| 2b206d42 | List schedule on a winner tree (test: bit-equal to the heap on 400 random cases with ties). |
| 7ed346d1 | RequestId-keyed maps on the hot path (tier reads, request ledger, fresh reads, PD hand-off, PP/router) use `IdMap`. |
| 11f814e2 | In-place walk: full plan only when the tier lookup's best hit is in tier 1 (the only case staged on DRAM's queue). |
| d2bd9528 | Winner tree keeps each node's time inline (adjacent-sibling compares). |
| 5c16b669 | Session-keyed tier entries, prefix-cache entries, tier-read stored counts and PP session placement use `IdMap`. |
| cf4f608f | List schedule: the first wave fills slots in order and the tree is built once. |
| 81d0b200 | launcher `--order longest-first` (default unchanged; outputs and sweep manifest do not depend on launch order). |

Why the hash-map swaps are safe: none of these maps is iterated in an order that reaches output. They are only
summed, sorted after a drain, or read by key, and their order was already randomized per process by
`RandomState`. The bit-identity checks below confirm it.

Earlier proposal D (compact decode fields) was not done. `visit_decode_members` + `accepted_length` are still
4-9% (see section 6).

## 3. Measured speedup per step (pakuchi, c2048, 2400 s sim; wall s / x real-time)

| step (cumulative) | p4d4 | p16d16 | p32d16 |
|---|---|---|---|
| base (eed93953, binary e3cd28c2 = the 17_rerun binary) | 24.61 / 97.5 | 108.65 / 22.1 | 328.32 / 7.3 |
| + 8272dff1 in-place loading walk, SJF BTreeMap | 23.08 / 104.0 | 101.54 / 23.6 | 229.18 / 10.5 |
| + 34f5215e, 40b10257 (DSA row cache, lazy peak) | 20.32 / 118.1 | 89.00 / 27.0 | 198.40 / 12.1 |
| + 2d1dc6c9, 2b206d42, 7ed346d1 | 21.38 / 112.2 | 93.40 / 25.7 | 193.54 / 12.4 |
| + 11f814e2 tier-1 filter | 21.32 / 112.6 | 93.15 / 25.8 | 155.24 / 15.5 |
| + d2bd9528 inline winner tree | 18.36 / 130.7 | 82.92 / 28.9 | 143.23 / 16.8 |
| + 5c16b669 session IdMaps | 17.75 / 135.2 | 79.94 / 30.0 | 126.86 / 18.9 |
| + cf4f608f first wave (HEAD) | **17.11 / 140.3** | **76.94 / 31.2** | **125.45 / 19.1** |
| speedup vs base | **1.44x** | **1.41x** | **2.62x** |

Per request: 0.307 / 0.331 / 0.734 ms -> 0.213 / 0.235 / 0.281 ms. Per iteration: 0.151 / 0.168 / 0.542 ms ->
0.105 / 0.119 / 0.207 ms. The 48-GPU run is now within 1.3x of 8 GPUs per request (it was 2.4x).

The row "+2d1dc6c9 …" is within noise of the row above it; those commits were kept because each one removed
its symbol from the profile. Full-length 12600 s runs on 5c16b669: p32d16 c2048 696.5 s (18.1x) and p4d4 c2048
116.3 s (108.3x). In the contended 17_rerun batch they took 1697 s and 208 s. That comparison is not
like-for-like: the 17_rerun numbers include contention.

## 4. Identical-output evidence

`cmp.sh` (copy in `logs/20261128_18_sim_speed/pakuchi/cmp.sh`) requires every file under `raw/` to be
byte-identical: request_slo, request_state, gpu_cluster, cost_log/*, cost_manifest/*, kv_snapshot/*,
prefix_cache_event/*, kv_cache.json, lookup_warnings.json. It skips `params.json`, `run_meta.json`, and
`command.txt` / `run_config.yaml`, which differ only in log_dir (checked by diff). `summary.json` must be
equal except `wall_s` / `realtime_x`.

- Determinism of the base: two base p32d16 runs (one under perf) were identical: 97 raw files + summary.
- Every step above against base: p4d4 18 files, p16d16 57 files, p32d16 97 files, **0 differ** at c1..c7.
  One early compare of c7/p16d16 ran before its writers finished and showed differences; re-run after
  completion: 0 differ.
- Full length (12600 s) on 5c16b669 against the 17_rerun outputs made by the base binary on pakuchi:
  `pd_ep4/v31/p32d16_c2048` 97 files 0 differ; `pd_ep4/v31/p4d4_c2048` 18 files 0 differ.
- Tests: `just test-cpu 16` (first on 11f814e2 + launcher, re-run on HEAD cf4f608f, see test_cpu_head.log): HEAD 5926 passed, 35 skipped; Rust 2105 passed, 0 failed
  (`logs/20261128_18_sim_speed/test_cpu.log`). New tests: `decode_topk_list_schedule_matches_a_heap`,
  `tests/test_launcher_launch_order.py`.
- Not run: `just test-presets`, the GPU tier.

## 5. Host-level effects and launcher

### Concurrency curve (pakuchi, N identical p4d4 c2048 d2400 runs started together, binary cf4f608f)

`curve2.py` wraps each run in `perf stat`. The counters cover the whole process, startup included.

| N | mode | batch s (start -> last exit) | sim wall median / max s | IPC | GHz | instr / req (M) | L2 miss / req (k) | DRAM fills / req (k) | remote DRAM |
|---|---|---|---|---|---|---|---|---|---|
| 1   | plain    | 50.6  | 17.06 / 17.06 | 2.43 | 2.24 | 3.70 | 6.8 | 5.6 | 15% |
| 16  | plain    | 53.5  | 17.25 / 17.86 | 2.49 | 2.24 | 3.64 | 6.5 | 4.5 | 7% |
| 32  | plain    | 56.9  | 17.23 / 17.92 | 2.37 | 2.24 | 3.65 | 6.4 | 4.5 | 9% |
| 64  | plain    | 67.8  | 17.86 / 18.33 | 2.20 | 2.24 | 3.66 | 6.5 | 4.6 | 11% |
| 128 | plain    | 88.0  | 18.26 / 23.11 | 1.73 | 2.24 | 3.68 | 6.4 | 4.5 | 9% |
| 160 | plain    | 124.5 | 18.57 / 21.21 | 1.37 | 2.24 | 3.76 | 6.6 | 4.7 | 16% |
| 128 | numactl node rr, membind | **77.1** | 17.84 / 18.15 | 1.82 | 2.24 | 3.64 | 6.1 | 4.1 | 1% |
| 128 | taskset 1 core each | 79.0 | 19.76 / 20.05 | 1.84 | 2.25 | 3.64 | 6.5 | 4.5 | 1% |
| 1   | LD_PRELOAD jemalloc | 48.6 | 16.36 | 2.43 | 2.24 | 3.63 | 6.3 | 5.3 | 8% |
| 128 | LD_PRELOAD jemalloc | 95.1 | 17.19 / 19.59 | 1.51 | 2.24 | 3.70 | 6.2 | 5.4 | 9% |

- Clock (2.24 GHz), instructions/request and misses/request stay flat. The **sim loop** slows by only 9% at
  N=160 (median 17.1 -> 18.6 s). On pakuchi, cache capacity, DRAM bandwidth and frequency do not limit the
  simulation phase at these N.
- What grows is **startup**: batch time minus sim wall is ~33 s at N=1 and ~106 s at N=160. A 1 s-sim run takes
  26 s before its first log line, with 6.3 GB peak RSS and 12 s of system time. perf shows CSV/serde parsing of
  the whole 1.5 GB `v31pd_wait60_r10_spec.csv` (csv_core, `text_generation::session::load`, a RandomState
  `HashMap<&str>` insert, serde_json number parsing) and the token-corpus build. All 160 processes parse the same
  file at once; the falling IPC above comes from this phase.
- NUMA round-robin (`numactl --cpunodebind=i%2 --membind=i%2`) helps both phases at N=128: batch -12%, sim max
  23.1 -> 18.2 s, remote DRAM fills 9% -> 1%. Pinning a run to a single core hurts the sim phase (+8%) because
  the writer threads share that core. jemalloc is -4% at N=1 but has a slower startup at N=128. It was not adopted.
- Memory: 4.5-6.5 GB RSS per run (mostly the parsed trace). At N=240 that is 1.1-1.5 TB of the 1.5 TB host.
- Cayenne was not measured. It was shared and loaded (load 100-140 from other users), so a curve there would
  have been confounded and would have slowed their jobs. The 11-27 cayenne observation (30 vs 80 concurrent:
  118 s vs 500-600 s) is consistent with SMT + oversubscription there: 112 physical cores, plus the other users.
  That part of the explanation is unverified.

### Launch order

The launcher starts runs in expansion order: presets in argv order, then compound/sweep order, behind one
semaphore (`launcher/sweep.py` `_run_sweep_async`, `ResourceScheduler`). In 20261128_17_rerun (594 runs, 34
presets, P=240), `pd_ep4_v31.yaml` came last alphabetically, so p28/p32d16 at high conc started 20+ min in and
formed the tail. `sched_sim.py` replays the batch with each run's observed wall and greedy list scheduling:

| P | given order | longest-first by duration x max_concurrency | longest-first by true wall | lower bound |
|---|---|---|---|---|
| 120 | 3662 s | 2569 s | 2471 s | 2429 s |
| 180 | 2929 s | 2425 s | 2425 s | 2425 s |
| 240 | 2636 s | 2425 s | 2425 s | 2425 s |

The cost estimate has a Spearman correlation of 0.87 with the observed walls. Implemented as
`--order longest-first` (81d0b200).

### Recommendation

- pakuchi: `--parallelism 160` (memory caps it before CPU; the sim loop is flat to 160) with
  `--order longest-first`. Wrap runs in NUMA round-robin; the launcher does not do this yet (see below).
  With the faster binary, the big runs stop being the tail: a 48-GPU 3.5 h run is ~12 min alone.
- cayenne: stay at <= ~60 concurrent sims while it is shared (112 physical cores; the 11-27 finding). Optimum not
  re-measured.

## 6. What remains

1. **Trace load at startup** (largest remaining sweep-level cost): ~26 s and 6 GB per process, ~100 s at 160
   concurrent. Options: a pre-parsed binary trace cache keyed by file size+mtime (mmap, shared page cache), or
   parse only the rows the run can reach. Expected: most of the 26 s, and less memory, so more parallelism fits.
2. **Remaining staged-pass cost on large PD** (p32d16 HEAD: TierChain::lookup 9%, may_plan_dram_read 9%,
   TierChain::tier 3%). The in-place walk still visits every queued request with a tier-1 entry once the HBM
   queue has stopped. An incremental index ("queued requests whose best hit is SSD") would make it O(1), but it
   must track tier-entry changes. Expected ~15-20% on p32d16.
3. **DSA top-k list schedule**: still ~14% of p4d4 with the exact winner tree. Per the user's ask, I measured
   closed-form approximations on 10,700 real batches dumped from p4d4/p32d16 (148 slots, next_n 8, median 56/105
   requests per batch; `topk_dump/approx.py`):

   | approximation | p4d4 mean / p99 / max error of the top-k kernel time | p32d16 |
   |---|---|---|
   | max(total/slots, max row) | 15.3% / 32.6% / 38.9% (always low) | 11.7% / 30.1% / 38.0% |
   | total/slots + max_row/2 | 5.5% / 21.1% / 30.7% | 4.8% / 21.0% / 37.3% |
   | 4-request coarsening | 60% | 32% |

   None is close enough for a knob (the target was <~0.5% on end metrics), so the exact version stays.
   Not tried: a histogram/run-length schedule (b) and its end-metric effect, and caching by batch signature (c),
   which is unlikely to hit because kv grows every iteration.
4. Remaining p4d4 items (HEAD profile): Cache1DLinear::eval 7.5%, CostTree::aggregate 6.7%, visit_decode_members
   + accepted_length ~9% (proposal D: compact decode fields), Cache2DLinear 3.4%, per-tick PpPdFlow /
   PpStagePoolController work ~5%. That last item is the fixed 100 µs tick; an event-driven skip of idle ticks is
   the structural lever.
5. Launcher NUMA round-robin (`numactl --cpunodebind/--membind` per run): measured -12% batch time at 128 runs;
   not implemented.
6. Within-run parallelism (phase 2, coarse option: workers advancing in parallel within a lookahead window) is
   assessed only. Workers share the `RequestStore` (`Rc<RefCell>`), the request ledger and the cluster/network
   state, so this is a multi-week refactor (Send/Sync data, a deterministic merge). On p4d4 one decode worker
   carries most of the per-iteration work, so the gain there would be small. On p32d16 the bound is the 4 decode
   workers' share against 32 prefill stage workers plus the global loop; I did not measure that split.
   Guess (unverified): <=2x on 48-GPU runs and ~1x on 8 GPUs.
7. Not run: `just test-presets` and the GPU tier. Not measured: cayenne. Speedups were measured on one preset
   family (pd_ep4 v3.1); colocated and AgentX runs were not timed. Colocated runs do not hit the PD prefill staged
   pass, so expect the p4d4-like ~1.4x there (unverified).
