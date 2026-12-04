# Launcher slot-refill gap (2026-11-29)

Branch `launcher-sched` (worktree `wt-launcher-sched`, off pd-cluster e98a1209; not merged):
7634d772 (slot first, per-run file work in threads, IO pool sized to parallelism, tests), 975bee01 (journal not fsync'd).

## Cause
Not the simulator and not the refill policy: the launcher's asyncio loop was blocked by synchronous file work.
Each run wrote ~10 fsync'd journal updates plus config/metadata/validation on the loop; on pakuchi's /mnt/storage
(rotational MegaRAID HDD) under the sweep's own output one fsync took 0.5-3 s. Evidence from
20261129_21_bigsweep_clean journals: `simulate.json` created_at spread over 0-18 min (~30-50 runs/min), the three
back-to-back stage files of one `begin_attempts` spread 1-3 s (0.1 s when the disk was quiet), and
`exited_at` lagged each run's "run complete" line by a median 223 s (max 690 s). Freed slots therefore looked busy
until the backlog drained at ~20 min, then 240 runs started together. Processes were not blocked before their
first log line (median 0.3 s after spawn).

## Fix
- `_launch_one`: take the simulation slot first, then the run-directory lease (so at most ~parallelism leases/fds,
  not 594 — the EMFILE trigger), then the setup; a completed run is settled without a slot.
- All per-run file work (journal, config YAML, metadata, artifact validation, `.complete`) runs via
  `asyncio.to_thread` in a pool sized max(32, min(parallelism, 256)).
- Journal writes keep atomic replace but drop fsync (they serve launcher-crash diagnosis; resume reads the
  fsync'd `.complete` marker).

## Verification (pakuchi, 240 p4d4 c1024-1980 d2400 runs, --parallelism 120, `timeline.py` from journals)
| launcher | makespan | slot utilization | exit noticed after last log (median / max) | setup per run (median) |
|---|---|---|---|---|
| pd-cluster e98a1209 | 294 s | 64% | 56.5 s / 112 s | — |
| + threads, slot-first (fsync kept) | 104 s | 61% | 1.0 s / 11.5 s | 11.4 s |
| + no journal fsync | 64 s | 83% | 0.7 s / 4.0 s | 2.2 s |
| + IO pool sized to parallelism (HEAD 975bee01) | **60 s** | **86%** | **0.5 s / 2.6 s** | |
Remaining idle is the tail of identical runs finishing together. Raw outputs + summary.json of all 240 runs
identical between the old and new launcher. Tests: `tests/test_launcher_slot_refill.py` (slow blocking IO does
not stall slots; leases only with a slot); pytest cpu tier (not needs_binary) 5897 passed.
Not run: the full 594-run batch again with the new launcher; `just test-cpu`'s needs_binary tests (fresh worktree).
