# L7 Sim core — the tick driver & trace frontend

The deployment-independent heart of the simulator: **one process, one sim thread,
one clock**. It loads a workload trace, drives whatever L6 `Flow` it is handed,
emits per-request parquet rows, and stops on a termination policy. Logging may
spawn writer threads, but the modeled simulation loop itself is single-threaded.
It knows nothing about *which* deployment it runs — it only ticks the `Flow` trait
and reads request lifecycle back from the shared store for logging.

This is the practical, code-matching reference; the code is the ground truth.
For the layer overview see `doc/detailed_design/L7.md`.

## Two parts

- **`frontend/` (L7-γ) — `TraceFrontend<Definition>`.** Loads a declared exact
  CSV schema into one concrete request family. `LoadedTrace` performs startup
  dispatch only; the tick loop receives the statically narrowed text frontend.
  Family definitions live one-per-file under `common/request_family/`; the
  directional text/media families remain distinct, while `omni_generation`
  alone accepts ordered mixed text/image/audio/video segment vectors.
  `ReplayScheduler` reads a separate `ReleaseMetadata` projection and composes
  three independent axes:
  - **Arrival mode** — `arrival_mode: trace_timed | saturated`. Trace-timed
    `drain_due(now, emit)` emits every `Request` whose **effective** arrival
    time `≤ now`, where effective time = `arrival_time / request_rate`.
    Saturated ignores the CSV timeline and `request_rate`: every unit is
    eligible from the start.
  - **Capacity** — `max_concurrency: N`, optional and independent of arrival
    mode. It caps active *units*, and a unit is a session when chained and a
    request otherwise. A unit that the cap held back is stamped with the instant
    its slot opened, not its trace arrival, so it is not charged for a wait the
    measured runner does not report either.
  - **Session dependency** — set by the trace, not the config: a trace with
    sessions (the `session` tag, or a format whose rows are rounds) chains them,
    and one without has none to chain. Independent rows have no causal gate.
    Chained session heads follow the arrival mode and the cap, while each
    successor waits for predecessor completion plus `tool_wait_after_ms`. A
    later round's own arrival is its session's, so replaying it independently
    would release a whole conversation at once.

  All combinations are valid; the axes were deliberately split apart because a
  capped replay of a recorded timeline is a real workload and a single fused
  enum could not express it.

  **Optional CPU front end (`frontend/server.rs`).** On independent text
  traces, `workload.frontend_workers` selects the number of FIFO workers
  rendering and tokenizing prompts. The cost in milliseconds is
  `frontend_fixed_ms + frontend_us_per_prompt_token * (input_len + prefix_len) / 1000`.
  Both costs default to zero and require a worker count when nonzero. Omit
  all three settings for the usual release behavior. Traces with chained
  sessions reject this option.

  The client waits for trace eligibility and a `max_concurrency` permit,
  then sends the request to the CPU queue. The request holds this permit
  while queued, during tokenization and throughout engine processing.
  With one permit and two CPU workers, the second request starts tokenizing
  only after the engine finishes the first request. This differs from the
  original #150 proposal, which placed the cap after tokenization.
  Zero CPU cost gives exactly the direct replay path.

  CPU workers finish in service-time order, with ties broken by trace row.
  The scheduler keeps one completion per worker. With a cap, a FIFO also
  stores the row index and send time of clients waiting for CPU service.
  Uncapped replay leaves those rows in the shared trace until a worker is
  free, retaining the rate-adjusted send time or zero for saturated replay.

  `request_slo.arrival_time_ms`, TTFT and E2E use client send time. They
  include CPU queueing and service but exclude the wait for a permit.
  Engine stages and scheduling policies use the CPU completion time at
  release into L6. Requests still on the CPU side at the duration limit
  have no engine row.

  Under `chained`, a session takes its slot when its head is released and holds
  it until its final round completes — **including across tool waits**, when it
  has no request in flight at all. This is why the cap cannot be served by the
  in-flight count: that would hand the slot to another conversation and let
  both run. A successor therefore bypasses the capacity check entirely; its
  session already owns a slot, and re-gating it would deadlock, since the only
  thing that frees a slot is the session completion that successor leads to.

  **Cross-session edges (`dependency` tag).** Agentic traces (AgentX: an agent
  spawning subagents and joining on them) add edges between sessions, declared
  per row by req-frontend's `RequestDependency`: `spawned_by` (a session head
  released `spawn_wait_ms` after that request completes), and `depends_on`
  (`;`-separated requests that must all complete before this round is released,
  on top of its own release). `frontend/dependency.rs` resolves the ids to rows
  once at parse time and rejects unknown ids, a spawn of a later row or of the
  same session, `depends_on` on a top-level head, and cycles; the resolved
  edges live in the release graph (`frontend/graph.rs`) that the trace cache
  maps. A spawned session joins its spawner's *session tree*, and the tree is
  the capacity unit: the root keeps its slot until every session of the tree
  has finished, so a lane stays busy while its subagents drain. Spawned heads
  bypass the cap like successors do. A round still blocked by `depends_on` when
  it becomes due is parked and released at the completion that clears it.
  Without the tag no dependency state exists and the replay is the plain
  chained one.

  **Idle caps (`tree_idle_cap_s`, `system_idle_cap_s`).** AIPerf's agentic
  replay shortens idle time at run time, which a trace row cannot express:
  while nothing of a session tree is in flight, the tree's pending timers
  (tool waits, spawn waits) move earlier so it idles at most the tree cap; while
  nothing at all is in flight, every pending timer moves so the system idles at
  most the system cap. Without the `dependency` tag each session is its own
  tree, so the tree cap clips each tool wait. Session heads keep their
  arrivals. A cap on a trace without sessions is an error.

  **Repeat (`trace_repeat`, `trace_shuffle_seed`).** `frontend/repeat.rs`
  replays the loaded trace several times before the release graph is built,
  one session tree (or session-less row) as the unit: copy `k > 0` suffixes
  its ids with `#k` and keeps its `spawned_by` / `depends_on` / `prefix_from`
  references inside the copy, and copies follow one arrival period apart. A
  seed permutes the trees of all copies as CPython's `random.Random(seed).shuffle`
  does and reassigns tree arrivals by position, as
  `trace/pd_cluster/v31_for_sim.py --repeat K --seed S` does to a file. A
  repeated trace is parsed rather than read from the trace cache.

  The frontend owns the in-flight ledger (`emitted − completed` fed back via
  `record_completion`); the tick loop is a pure consumer of
  `submitted`/`in_flight`/`num_completed`.

  The drain loop lives here so a caller can't under-drain by polling once per
  tick. The text schema is four columns (`id,input_len,output_len,arrival_time`) and is declared as
  `input_file_format: text-generation-independent`. An optional `prefix_len`
  column pins a resident prefix (`SessionInput::PinnedPrefix`); req-frontend
  does not declare it yet, so `frontend/pinned_prefix.rs` reads that format
  itself when the column is present and defers to req-frontend otherwise.
  Likewise `frontend/cross_prefix.rs` reads session-execution-v2's optional
  `prefix_from,prefix_from_len` columns (a cross-stream shared prefix,
  `SessionInput::Session::prefix_source`; `trace/README.md`), which the trace
  cache stores as a sparse table beside the rows.

  A text-generation trace is parsed once into a binary **trace cache**
  (`frontend/cache.rs`, default `.trace_cache/` next to the first trace file)
  that later runs memory-map: rows, source ids and accept-rate profiles, plus
  the release topology (`frontend/graph.rs`: each row's session successor and
  whether it enters through a predecessor). A row is decoded only when replay
  releases it, so a cached load holds no per-row state of its own; the
  scheduler keeps the release facts of the head it is waiting on, so a head
  held back by arrival or capacity is decoded once, not on every tick. The key
  is the format version, a hash of the parsing and encoding sources, the declared
  format and tags, and each file's name, size and mtime; a stale or corrupt file
  is rebuilt, never fatal. `VIBESIM_TRACE_CACHE=off` disables it, `=rebuild`
  rewrites it, `VIBESIM_TRACE_CACHE_DIR` moves it; `simulator build-trace-cache`
  / `clear-trace-cache <config>` build or delete a config's cache, and the
  launcher builds one per distinct trace before a sweep. `RequestStore` opens
  empty `Option` slots on demand up to the largest released id; requests are
  inserted only when the scheduler releases them. Compact arrived/admitted id
  indexes keep lifecycle scans proportional to the relevant live set rather
  than every slot.
- **`run.rs` (L7-β) — `run_sim`.** The single tick loop. Returns
  `anyhow::Result<RunSummary>`.

## The tick loop

```rust
run_sim(flow: &mut dyn Flow, store, frontend, logger, cfg) -> anyhow::Result<RunSummary>
```

Each tick, in order:

1. **Drain arrivals** due by `clock` → `flow.on_arrival(req)` (the flow inserts
   facts into the shared `RequestStore`).
2. **`flow.tick(clock)`** → `Vec<OrchAction>`; each `Complete { req }` writes that
   request's terminal `request_slo` parquet row.
3. **Periodic `request_state` snapshot** (every `snapshot_dt`) — dense over the
   *admitted* set, so per-segment workload is a plain diff of consecutive
   snapshots. Plus a heartbeat log line.
4. **Termination check**: `DrainComplete` (trace exhausted + zero
   in-flight), `DurationReached` (`clock ≥ duration`, unless `run_to_end`), or
   `Stuck` (a watchdog: no arrival, admission, completion or processed
   prefill/output token for a whole 100 s sample, and no request that time alone
   releases; a run held at its concurrency cap can stall too). The first two are
   O(1); the watchdog sums the admitted requests' token progress once per
   sample, so a long decode tail with
   nothing completing is progress, not a stall.
5. **Advance** `clock += tick_dt`.

In-flight is tracked from arrival/completion **counters**, never by scanning the
store each tick (that scan was ~90% of runtime on large backlogs). Periodic steps
share one `EveryN` iteration gate.

At sim-end, `finalize` flushes the two streams over their respective scopes. The
final aggregate `request_state` census covers the admitted set, so work between
the last snapshot and sim-end is not lost. Partial `request_slo` rows cover every
still-incomplete arrived request, including a never-admitted pending tail whose
stage timeline is needed for queue/backpressure analysis. The
`census_already_written` guard skips the `request_state` census when the run
ended on a snapshot tick (`last_state_clock == Some(clock)`) to avoid duplicating
that aggregate row.

## `TickCfg` — the loop knobs

`tick_dt` 100 µs, `snapshot_dt` 10 s. The 10 s snapshot
cadence is the raw temporal resolution of segmented throughput. The 100 µs tick is
a deliberate quantization choice: per-iteration/token work is `O(events)`, not
`O(ticks)`, so a finer tick buys ~no accuracy for more iterations (the doc-comment
records the bias measurements).

## `RunSummary` — the end-of-run artifact

Written to `<log_dir>/summary.json` once every log is known to be complete (and rendered to the end-of-run log lines from
the same struct, so they can't diverge). Every field **except** `wall_s` /
`realtime_x` is **deterministic** given a fixed trace + config + cost model:
finished count, prefill/decode/total tokens and their throughput — all in
**simulated** time (the modeled cluster's serving rate), not wall time. `wall_s` /
`realtime_x` are the *simulator's own* speed (host-load dependent) — for
trend/bench, never a tight assertion. `TerminationCause` records why the loop
stopped.

## How it's driven (the binary)

`main.rs` is the L7 CLI that wires this core. `Run` (and `build-cache-only` /
`dry-run` / `list-params` / `kernel-query`) is the entry: parse the structured
`RunConfig` → `LoadedTrace::load` → narrow to the current text family → reserve
empty store slots → `deployment::build_flow` to get the `Box<dyn Flow>` →
`LoggerSession::open` → write `raw/run_meta.json` (the
registry/KV/comm facts borrowed from `flow.cluster()`) → `run_sim` → serialize
`summary.json`. The launcher
spawns this binary (see `launcher/README.md`).

## Up / down

- **Above (driver):** the `simulator` binary's `run` subcommand; one level up,
  the Python launcher spawns it.
- **Below (used):** the L6 `Flow` it ticks (built by the `deployment` layer), the
  `LoggerSession` it writes parquet through, and the `SharedRequests` store it
  reads lifecycle state from.
