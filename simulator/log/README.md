# Log — streaming parquet output

Cross-layer logging: turn the sim's per-request and per-iteration events into
parquet streams plus JSON sidecars (`run_meta.json`, `kv_cache.json` and
per-worker `cost_manifest/*.json`) under `<log_dir>/raw/`. The design
constraint is that **logging must not slow the sim**: the sim thread only fills
row buffers and hands full chunks to a background thread that does the heavy
parquet encode + ZSTD compression off the critical path.

This is the practical, code-matching reference; the code is the ground truth.
This README specifies the *tables* — the schemas, the two-tier (per-request
vs. cost_log) split, the replay flow, and the split between the sim thread and the
writer thread.

## The threading model (`stream.rs`, shared by every stream)

```
sim thread                         bounded sync_channel (64 chunks)            writer thread
  push Entry into Vec  ──fill──▶    [chunk] [chunk] ...  ──backpressure──▶   *_to_record_batch
  at ROWS_PER_CHUNK (8192):                                                 ArrowWriter::write
  send the chunk, swap a fresh Vec                                          (dict / RLE / stats / ZSTD-L3)
```

The channel is **bounded**, so a slow writer applies backpressure instead of
growing memory without limit (sized so a dense `request_state` snapshot — tens of
chunks in one tick — queues without stalling the sim). Dropping a stream sends
the buffered rows, closes the channel and waits for the file. Files are created **lazily** on the first non-empty write, so a
stream that never produces a row leaves no file behind.

`cost_log` chunks are recycled instead of swapped for fresh ones: after converting
a chunk, the writer clears it (capacity kept) and hands it back on a second bounded
channel (`RECYCLE_CAP` = 1), and the sim thread refills a returned chunk before it
allocates. A chunk's buffers are up to `CHUNK_BYTE_BUDGET` (64 MB); freshly
allocated, they can come back as untouched pages, and filling them page-faulted
~2M times in a 3 h GLM-5.3-Flash DP8 run, which slowed the sim thread whenever the
allocator had no freed memory to reuse.

`cost_log` chunks are cut by rows, but their `slot_input` JSON is not bounded by
rows. Readers decode by row count too, so a `slot_input` column must stay small
per row, not just per write: a kernel input logs totals over its query rows, not one
value per row (`DsaSparseIndexRemapKernelInput`). As a writer-side guard the writer still converts one chunk into as many
record batches as keep each batch's `slot_input` under 1 GiB
(`MAX_SLOT_INPUT_BYTES_PER_BATCH`).
A failed write never stops the sim, but a run can't succeed with incomplete logs:
the stream deletes its partial parquet and keeps the error in memory;
`main` and timing-predict close every stream, ask for the errors
(`take_log_failures`) and exit with them. A run publishes `summary.json` only after
that check. Before a run opens a stream it deletes the summary and logs an earlier
run left in that `log_dir` (`clear_previous_run`): only the files the streams write,
and never through a linked directory, which is an error. A `log_dir` that cannot be
written panics when a stream opens.

## Directory map

Speculative iterations append nullable `groups.speculative_geometry` JSON with
`draft_tokens`, `max_model_len`, prefill `(prefix, query)` pairs and decode
`(final_context, query)` pairs. Ordinary rows leave it null. These are raw request
shapes, not kernel FLOPs or bytes; the independent model accountant owns those
formulas. Geometry is encoded on the writer thread.

`request_slo.speculative_progress` independently persists admission/completion
observations: verify width, completed prefill chunks and decode rounds, resident
KV sum, the verify rows and causal query-key pairs those rounds ran (fewer rows
in a round clipped at `max_model_len`), emitted tokens, and an optional pending
prefill or `(resident, rows)` decode. This bounded
per-request record survives optional timing logs being disabled. Pending work
lets conservation account exactly for a sim-end stop before completion. Rejected
candidates remain part of executed work; only committed output advances KV.

```
schemas.rs        Arrow schemas for the streams + ALL_STREAMS. The cost_log
                  envelope (universal columns) vs. the full cost_log schema
                  (envelope + per-group input_section + per-slot breakdown lists).
rows.rs           Per-table row types (RequestStateEntry, RequestSloEntry,
                  CostLogEntry, GroupInputLog, FinalPhase) + their
                  `*_to_record_batch` Arrow conversions + CostLogChunk.
parquet_writer.rs StreamingParquetWriter: append RecordBatches to one file, lazy
                  create on first row, ZSTD-L3. The shared low-level writer.
stream.rs         BackgroundWriter + RowStream: the writer thread, the bounded
                  channel and the failure rule every stream below uses.
session.rs        LoggerSession — the per-REQUEST streams (request_state +
                  request_slo). Opened by the L7 run loop.
cost_logger.rs    CostLogger — the per-ITERATION cost_log stream, standalone so it
                  doesn't perturb the per-request streams. Owned by each L5 worker.
kv_sampler.rs     KvSampler — per-worker KV occupancy sampling and parquet writer.
prefix_cache_logger.rs
                  PrefixCacheLogger — exact per-worker retained-prefix mutation
                  replay, ordered independently of sampled occupancy.
network_logger.rs NetworkLogger — the shared GpuCluster transfer stream writer.
run_meta.rs       write_run_meta — the run_meta.json GPU-facts sidecar (plain
                  serde_json, not parquet / not threaded).
kv_cache.rs       write_kv_cache — the kv_cache.json per-pool capacity sidecar,
                  and the text form `simulator kv-cache` prints.
```

## The streams & files (under `<log_dir>/raw/`)

| File | Writer | Opened by | Content |
|---|---|---|---|
| `request_slo.parquet` | `LoggerSession` | L7 `run_sim` | one terminal row per completed request, or one sim-end partial row per incomplete arrived request; includes the request's nullable TTFT/TPOT/E2E SLOs, declared prefix tokens, and nullable admission-time cache-hit tokens |
| `request_state.parquet` | `LoggerSession` | L7 `run_sim` | periodic dense snapshot over the admitted set |
| `cost_log/worker_<pool_tag>_<worker_id>.parquet` | `CostLogger` | each L5 worker | one row per logged iteration (every iteration by default; see `io.cost_log_mode` below): envelope + per-group `input_section` + the CostTree per-slot breakdown |
| `cost_manifest/worker_<pool_tag>_<worker_id>.json` | `CostLogger` | each L5 worker | the matching `CostManifest` (slots + flat aggregation nodes) written once at open; absent under `io.cost_log_mode: off` |
| `kv_snapshot/worker_<pool_tag>_<worker_id>.parquet` | `KvSampler` | each KV-owning L5 worker | throttled per-partition active/retained-prefix/projected/promised KV series, in the pool's KV units |
| `prefix_cache_event/worker_<pool_tag>_<worker_id>.parquet` | `PrefixCacheLogger` | each prefix-capable KV-owning L5 worker | every session-cache ownership transition, with exact entry/cache before and after token counts |
| `gpu_cluster.parquet` | `NetworkLogger` | shared `GpuCluster` for PD/AFD/PP | one resolved cross-worker transfer with both endpoints, timing window, and the `fabric` that priced it |
| `run_meta.json` | `run_meta` | L7 (pre-loop) | GPU registry (each GPU's `nvl_domain`), worker grouping, KV pools (`capacity_units`, `bytes_per_unit`, `kv_overhead`), comm groups, stage vocabulary, and `cost_log` (`mode`, `stride_iterations`) |
| `kv_cache.json` | `kv_cache` | L7 (pre-loop) | one entry per KV pool (`pool_tag`, `pool`, `worker_id`, `group_id`, `gpu_name`): the GPUs one partition spans (`attention_shards`; bytes are over the partition), the model's declared layout (`parts`, `engine`; each part gives its `model`, its `precision` (`label`, `tensors`), its `overhead` (`padded_bytes_per_entry`, `copies`, and `stored_in`: `shared_pool`, or `own_pool` / `preallocated_slots` for a part the engine keeps outside its pool, which no charge, `request_parts` entry or byte total below includes), one entry's `bytes_per_entry` over the partition, `one_copy_bytes_per_entry` stored once and `per_gpu_bytes_per_entry` on one GPU), the resolved options, what each part is charged (`bytes_per_unit`, `capacity_units`, units and the copies a running request holds per part (`held_copies`), whether vLLM's estimate adds the align copy), and the result (units per request in vLLM's estimate and its per-part split `request_parts` at `max_model_len`, the units admission holds `admission_units_at_max_model_len`; each part's `bytes` over the partition, `per_gpu_bytes` and `one_copy_bytes` (the model's own bytes, stored once), and the request's `bytes_at_max_model_len`, `per_gpu_bytes_at_max_model_len`, `one_copy_bytes_at_max_model_len`, `replication_at_max_model_len` (copies from parts replicated across ranks) and `amplification_at_max_model_len` (partition bytes over one copy: replication times engine overhead); max concurrency under this and the other `kv_overhead`, `capacity_tokens` when every part grows per token). `simulator kv-cache <config>` prints it per GPU for reading, or the same JSON with `--json` |

`network_event` remains a reserved schema with no writer; production transfer
logging uses the richer `gpu_cluster` stream.

For prefix-aware text requests, `request_slo.declared_prefix_tokens` is the
immutable request requirement and `prefix_cache_hit_tokens` is the worker-local
observation copied at successful admission. A null hit means the request never
reached prefix resolution; zero is a resolved cache miss. Consumers derive miss
tokens as `declared - hit` and the hit rate from those two counts rather than
depending on another redundant column. `fresh_prompt_tokens` separately records
the immutable new suffix, while `prefill_processed` records work actually done;
`target_output_tokens` is the output length the request asks for, and
`num_output_tokens` what it produced.
Once a request has produced its first output token, conservation therefore has
the exact request-level invariant
`prefix_cache_hit_tokens + prefill_processed = fresh_prompt_tokens + declared_prefix_tokens`.
A pinned prefix (the independent format's `prefix_len` column) is declared and
always hit: `declared_prefix_tokens = prefix_cache_hit_tokens = prefix_len`. It
writes no `prefix_cache_event` row because it never enters the shared cache.

The nullable `declared_ttft_slo_ms`, `declared_tpot_slo_ms`, and
`declared_e2e_slo_ms` columns preserve the trace's per-request obligations.
Null means that metric was not bounded for that request; the three columns are
independent and scheduling priority is not an SLO column.

`kv_snapshot.active_kv` is total committed attention KV and therefore already
includes retained prefix-cache entries. `retained_prefix_kv` exposes that component
without creating another pool: it is captured from the same raw submit that set the
throttle window's `active_kv` peak. Consequently every new-schema row satisfies
`retained_prefix_kv <= active_kv`, and `active_kv - retained_prefix_kv` is the
non-prefix committed occupancy represented by that sample.

`prefix_cache_event` is the non-sampled operation replay. A session request that
successfully reserves KV emits `activate`: `hit` destructively transfers the
whole retained entry to the active request, while `miss` records a resolved cold
lookup. Request completion emits `retain`; PD prefill emits it only after the
decode pull acknowledgement releases held source KV. Cache removals emit
`evict`, with one of `active-kv-pressure`, `replacement-policy`,
`retention-capacity`, or `same-session-replacement`. A completed session that
cannot retain any KV still emits `retain/no-cache-capacity` with a zero-sized
transition.

`sequence` is strictly increasing within one worker file and totally orders
events that share `time_ms`. Replaying rows in sequence per partition must obey:

```text
cache_used_after
  = cache_used_before - entry_tokens_before + entry_tokens_after
next.cache_used_before = previous.cache_used_after
```

The worker constructs these rows through `PrefixCacheEventKind`, whose typed
variants pair each operation with only its legal reason family. `operation` and
`reason` become strings only at the parquet boundary.

The row's `request_id` identifies the operation trigger and `session_id`
identifies the mutated entry. `requested_tokens` and `hit_tokens` explain an
`activate`; for a partial declaration the entire count-only entry is removed but
only the declared portion is a hit, and only up to the entry's last resume
position. `full_hit_tokens` is the hit the entry would give if every position
were resumable; its gap to `hit_tokens` is what resume positions cost. This stream does not mirror active decode
growth and does not maintain a second cache ledger: `PrefixCache` returns the
mutation receipts that are written verbatim. `kv_snapshot` remains the compact
occupancy view; `prefix_cache_event` is the exact diagnostic replay.

## cost_log & the manifest (INV-5)

**Which iterations are logged** is `io.cost_log_mode` (`CostLogPolicy`):

| Mode | Rows | When to use |
|---|---|---|
| `full` (default) | every iteration | any run whose kernel-level reports you read |
| `stride` + `cost_log_stride_iterations: N` | iterations with `iter_id % N == 0`, all their sections | sweeps that read kernel shares / optimality as estimates |
| `off` | none; no `cost_log/` or `cost_manifest/` (an earlier run's files for the same workers in a reused `log_dir` are removed) | sweeps that read request metrics only |

On a long high-concurrency run the cost log is the largest output, and
capturing and writing it can be a large share of the sim's wall time (measure
it per deployment: compare a `full` run's wall with an `"off"` run's). The mode
changes only which rows are written: the simulated
timeline, `summary.json` and the request streams are identical in every mode.
In a YAML preset write `cost_log_mode: "off"`: bare `off` is YAML 1.1 `false`,
which the launcher rejects. `run_meta.json` records the mode so the analyzer weights a sampled log by `N`
and labels its reports, and reports the `cost_log` subjects unavailable under
`off` (see `analyzer/README.md`).

The `cost_log` row carries the per-slot breakdown as **position-keyed parallel
lists** — `slot_time_ms` (`List<f32>`), `slot_coverage` (`List<u8>` of
`CoverageFlags` bits), and the captured `slot_input` column — never slot *names*. Names
live once in the per-worker `cost_manifest/worker_<pool_tag>_<worker_id>.json`
sidecar (which also carries the flattened aggregation nodes), so a consumer
reproduces `total_time_ms` from a row's per-slot times by re-running
`CostTree::aggregate`, and labels the list positions from the matching manifest.
The row carries `pool_tag` because `worker_id` is per-pool; consumers key
manifests by `(pool_tag, worker_id)`. See [COST_TREE.md](../kernel/COST_TREE.md)
for the manifest shape. The worker fills the per-slot buffers during its CostTree
eval pass and hands them to `CostLogger::record` (slot-aligned, one input list per
row).

The captured `slot_input` values are handed over as inline enums and **serialized to
JSON strings on the writer thread** (`*_to_record_batch`, off the sim's critical
path), with a `"null"` fallback if serialization fails — never panicking the run.

## Up / down

- **Above (writers):** the L7 `sim` loop (`LoggerSession` + `run_meta` +
  `kv_cache`), each
  KV-owning L5 worker (`CostLogger` + `KvSampler`), and the shared `GpuCluster`
  (`NetworkLogger` for PD/AFD transfers).
- **Below (used):** Arrow / parquet (`arrow_array`, `arrow_schema`, `parquet`
  with ZSTD).
- **Consumer (downstream):** the standalone `analyzer` crate reads these parquet
  streams + JSON sidecars back (see `analyzer/README.md`).
