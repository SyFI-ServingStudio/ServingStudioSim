# Trace-load cache (2026-11-29)

Branch `trace-cache`, in worktree `/raid/kanzhu/ServingStudio/wt-trace-cache`, rebased onto `pd-cluster` a9b8f7ca.
Not merged. Commits:

- 2d1f5dc9: the cache itself.
- 697cd9d2: dependency resolution from mapped ids.
- f56681ac: launcher prebuild and the shared remote cache directory.
- 0eb74426: launcher robustness fixes and tests.
- 8b4cbb9a: layout fingerprint in the key, full open-time checks, rebuild/clear subcommands.
- 29a6f59b: launcher `--rebuild-trace-cache`.

Scripts and results are in `wt-trace-cache/logs/20261128_19_trace_cache/` and on pakuchi in
`/mnt/storage/kanzhu/vibesim-remote/logs/20261128_19_trace_cache/` (curve) and `.../20261128_18_sim_speed/runs/tc_*`.

## Summary

- On a cache hit, run startup drops from **27.9 s to 4.0 s**, and peak RSS from **6.3 GB to 1.9 GB**.
  Measured alone on pakuchi, p4d4 c2048, v3.1 PD trace (1.5 GB, 9.9M rows). Host memory per run falls from
  6.0-6.5 GB to 1.15-1.2 GB.
- With N runs started together, startup goes from 29 / 39 / 69 s to 4.4 / 6.1 / 11.7 s at N = 1 / 64 / 160.
  **N = 240 now fits**: 19 s startup and 275 GB of host memory in total. Before, it would have needed ~1.5 TB, more
  than pakuchi has.
- Outputs are bit-identical with and without the cache. Checked on p4d4, p16d16 and p32d16 c2048 (18, 57 and 97 raw
  files plus summary.json), and on an AgentX run that carries the dependency tag (47 files).
- `just test-cpu` passes on HEAD: 5929 pytest and 2112 Rust tests.
- `--remote` works end to end. There is one pre-existing launcher issue on `pd-cluster`, described in section 5.

## 1. Where the 26 s and 6 GB went (before)

These are startup-phase probes, since removed. Measured alone on pakuchi with the p4d4 config and 1 s of simulated
time, so the numbers are startup only:

| phase | cumulative s | RSS |
|---|---|---|
| req-frontend `session::load`: CSV + serde. Every row holds `String` ids, and `accept_rate` is a JSON array parsed per row. | 18.4 | 3.9 GB |
| rows -> `ScheduledRequest` (rows and requests live at once) | 20.3 | 5.4 GB (peak 6.3) |
| `finish_loading`: duplicate-id `HashSet` over 9.9M `String`s | 22.4 | 3.5 GB |
| arrival-order check, dependency resolve, replay scheduler | 23.2 | 4.0 GB |
| `check_trace`: cloned a `String` id per request, per pool | 23.6 | 4.0 GB |
| PyO3 bridge, then `build_flow` (kernel caches) | 24.2, then 26.7 | 4.5 GB |

Total: 27.9 s wall (22 s user, 10 s sys). About 23 s of that is the trace. In steady state the trace takes ~400 B
per request: the ScheduledRequest with its per-request accept-rate `Vec<f32>`, the source-id String, and the
release copies.

## 2. Design

**What is cached.** `simulator/src/sim/frontend/cache.rs` holds the run-independent part of a load: parse,
validation, dense ids and per-row facts. These depend only on the trace files and the input schema/tags. The
run-dependent part is computed on top at every load: ArrivalSchedule, CapacityLimit, releases, dependency
resolution and the replay scheduler.

**File layout.** One 88-byte little-endian record per row holds:

- release facts;
- SLOs and priority;
- the session input (standalone, pinned or session);
- prompt and output token counts;
- an index into a table of distinct accept-rate profiles (v3.1 has one profile per session);
- an index into the declared-dependency table.

Request and session source ids are stored as string tables. Everything is read with `from_le_bytes`; no unsafe
casts.

**Loading.** The file is memory-mapped read-only with `memmap2` (new dependency), so concurrent runs share one copy
in the page cache. A row is decoded into its `ScheduledRequest` only when replay releases it. Only rows that are
actually released, about 80k of 9.9M for p4d4 over 2400 s, ever become objects. Source ids are read from the
mapping only for error messages and `workload-plan`. `check_trace` now reads row shapes and no longer clones an id
per request. Dependency resolution borrows ids from the mapping.

**Key and invalidation.** The key is `FORMAT_VERSION` (bump it whenever the parse or the encoding changes), plus the
format and tags, plus each file's name, size and mtime in ns, like the launcher's trace identity. The header stores
the full key and the total length; a mismatch or a truncated file means rebuild. Writes go to a temporary file
and are atomically renamed into place, so concurrent builders are safe.

**Knobs.**

- `VIBESIM_TRACE_CACHE=off` disables the cache, falling back to the old parse path.
- `VIBESIM_TRACE_CACHE_DIR` sets the cache location. The default is `.trace_cache/` next to the first trace file,
  and it is gitignored.

**Launcher.**

- `prebuild_caches` runs the new `simulator build-trace-cache <config>` once per distinct trace (files + format +
  tags), up to 4 at once. A failure is only reported; each run then parses its trace itself.
- `--remote` never ships `.trace_cache/`.
- Remote jobs set `VIBESIM_TRACE_CACHE_DIR=<workdir>/trace-cache`, shared across code versions; this is safe because
  the key holds size and mtime.

**Format choice.** I did not use Arrow IPC (see my earlier message). Startup time and memory sharing would be the same,
and Arrow costs more code for a private, rebuildable cache. Making Arrow/Parquet the canonical trace format is a
separate cross-repo change (req-frontend, TraceLab).

## 2b. Maintainability (the five requirements)

1. **Automatic layout fingerprint.** The key holds `layout_fingerprint()`, a FNV hash over `include_str!` of every
   source file that decides what a cached row parses or decodes to: `cache.rs`, `arrival.rs`, `schema.rs`,
   `pinned_prefix.rs`, `common/{time,request}.rs`, `common/request_family/{autoregressive,text_generation}.rs`,
   and req-frontend's `input_file_schema.rs`, `format/text_generation/{session,independent}.rs` and
   `tag/{mod,session,slo,priority,speculative,dependency}.rs`. Any edit to them gives every trace a new key, so a
   forgotten `FORMAT_VERSION` bump cannot read stale data. The cost: a comment edit in those files also forces one
   re-parse per trace.
2. **Equality tests in `just test-cpu`** (`sim::frontend::cache::tests`). Four fixtures cover sessions with
   SLO/priority/speculative (scalar and vector accept rates, blank cells), a dependency tree, an independent format
   with the session tag, and pinned prefixes. The tests assert, cached against parsed:
   - every `ScheduledRequest` (PartialEq);
   - the releases `Vec`;
   - request and session source ids;
   - the resolved `ReleaseDependencies` (PartialEq);
   - `plan_rows`, the `check_trace` shapes, and the full release sequence of a replay to exhaustion.
3. **Failure falls back to the CSV parse.** At open, every record and table is checked: section order and bounds,
   string-table offsets and UTF-8, profile kinds and lengths, decodability of every dependency entry, and each
   record's kind, profile index and dependency index. A missing, stale, truncated or inconsistent file is parsed and
   rewritten, with a warning; an unwritable cache dir is only warned about. A test corrupts the file six different
   ways and checks each is rebuilt, with identical plan rows and a byte-identical rewritten file.
4. **One module.** `simulator/src/sim/frontend/cache.rs` holds all of the layout. Its module doc says what is
   cached, how staleness and failure are handled, the knobs, and how to extend it. Nothing outside reads the layout;
   the frontend calls `CachedTrace` accessors only.
5. **Clear and rebuild commands.** `simulator clear-trace-cache <config>` deletes every cache of that trace, all
   layouts included. `simulator build-trace-cache [--rebuild] <config>` builds one. The launcher's
   `--rebuild-trace-cache` rewrites each trace's cache in the prebuild. `VIBESIM_TRACE_CACHE=off` disables the cache.

## 3. Measurements (after)

### Alone (pakuchi)

| case | before | after (hit) | first use (miss: parse + write) |
|---|---|---|---|
| v3.1 PD trace, p4d4, startup only | 27.9 s, 6.3 GB peak | **4.0 s, 1.86 GB** | 33.2 s, 7.1 GB |
| AgentX `agentx_long_c3584` (484 MB, 2.16M rows, dependency + speculative), 1200 s sim, whole process | 25.7 s, 2.29 GB | **15.5 s, 1.41 GB** | 29.8 s (parse 7.4 s) |

For AgentX on a hit, the trace takes <=0.3 s of the ~6 s startup. The rest is the PyO3 bridge and the kernel/flow
build (~2.5 s). Cache sizes are about 0.8-0.9x the CSV: 1.21 GB for v3.1 and 0.43 GB for AgentX c3584.

### Concurrent runs (pakuchi, N identical p4d4 c2048 d2400 runs started together)

Columns are median per run. "Startup" is process wall minus sim wall; "Mem" is host memory per run.

| N | before: startup | before: process | before: batch | before: mem | after: startup | after: process | after: batch | after: mem | after: sim wall |
|---|---|---|---|---|---|---|---|---|---|
| 1   | 29.1 s | 46.5 s | 46.5 s | 6.1 GB | **4.4 s** | 21.1 s | 21.5 s | 1.15 GB | 16.7 s |
| 64  | 39.2 s | 56.7 s | 66.1 s | 6.5 GB | **6.1 s** | 23.8 s | 25.1 s | 1.20 GB | 17.7 s |
| 160 | 68.9 s | 86.8 s | 117.7 s | 6.0 GB | **11.7 s** | 29.3 s | 31.2 s | 1.17 GB | 17.5 s |
| 240 | not feasible (~1.5 TB) | | | | **19.0 s** | 38.3 s | 40.8 s | 1.15 GB | 19.0 s |

Sim wall itself is unchanged (17.4 s before vs 16.7 s after at N=1).

### Whole-batch estimate

The 17_rerun batch had 594 runs at P=240 on pakuchi.

- Time: before, each run paid ~40-70+ s of startup at high concurrency; after, 6-19 s. That saves roughly
  594 x 50-80 s = **8-13 process-hours of the batch's 81** (~10-16%).
- Parallelism: more important than the time saved. Memory no longer caps it at ~160, since 240 concurrent runs need
  ~275 GB instead of ~1.5 TB. The makespan is still set by the longest run (~12 min for a 48-GPU 3.5 h run after the
  sim-speed branch).
- First use: each distinct trace costs one ~30 s build the first time; the launcher does this before the sweep.
- AgentX: there are 110 traces (53 GB of CSV), so the caches total ~45 GB if all are built (unverified).

## 4. Identical-output evidence

All raw files plus `summary.json` (minus wall time) were compared with `cmp.sh`.

- **Cache hit vs reference.** The reference is the merged sim-speed code (cf4f608f outputs, `runs/c7`). With the
  launcher prebuilding the cache (`runs/tc_on`): p4d4 18, p16d16 57, p32d16 97 files, **0 differ**.
- **Cache off.** `VIBESIM_TRACE_CACHE=off` (`runs/tc_off`) on p4d4 and p32d16: 0 differ against the same reference.
- **AgentX.** `pd_ep4/agentx/p12d16_c1024` config (trace c3584, dependency tag), 1200 s, run with the pre-cache
  binary (cf4f608f) and with the new one in three ways (cache off, miss, hit; the hit also after 0c83133b): 47 files,
  0 differ in every case.
- **Unit tests** (`sim::frontend::cache::tests`) compare every decoded row, release and source id with the parse on
  four fixtures:
  - SLO/priority/speculative with scalar and vector accept rates and blank cells;
  - a dependency tree;
  - an independent format with the session tag;
  - pinned prefixes.

  They also check the whole replay (plan rows, shapes, release order and times) for parsed vs writer vs reader;
  stale key, changed schema, rewritten trace and truncated file; and the off switch. Launcher tests cover one build
  per distinct trace/schema and none when off.
- **Re-run on the final HEAD (29a6f59b).** It has a new layout fingerprint, so the cache is fresh. p4d4, p16d16 and
  p32d16 (`runs/tc_head`): 18, 57 and 97 files, 0 differ against `runs/c7`. AgentX on a miss (`hit3`) and on a hit
  (`hit3b`): 47 files, 0 differ against the pre-cache binary.
- **`just test-cpu 16` on HEAD:** 5929 passed, 35 skipped; Rust 2112 passed.
- **Not run:** `just test-presets` and the GPU tier.

## 5. Not done / remaining

- **Remaining startup at high N** (19 s at 240) is the PyO3 bridge and `build_flow` (kernel cache build, ~2.5 s
  alone) plus page-ins. Next lever: cache the built flow inputs or the Python lookups (not investigated).
- **Per-process memory left on a hit:** the releases `Vec` (32 B/row, ~0.3 GB for 9.9M rows) and the replay
  scheduler chains. These could also be read from the mapping.
- **No garbage collection of old caches.** A regenerated trace leaves its old cache behind. The `.trace_cache/`
  directories under each worktree's `trace/` and `<workdir>/trace-cache` on remotes need occasional pruning.
- **Canonical Arrow/Parquet trace format:** proposed as a follow-up.
- **`--remote` end to end** (HEAD 29a6f59b, p4d4 d2400 on pakuchi): the job built the cache once, into the shared
  `<workdir>/trace-cache/`. The run mapped it (`9941100 rows from cache ... in 0.22s`, 143x real-time), and its raw
  files equal the reference (18 files, 0 differ).
- **Pre-existing launcher issue (not from this branch).** `pd-cluster` now tracks files under `logs/`
  (`logs/20261128_17_rerun/extract.sh`, `make_presets.py`). As a result, `--remote` ships `logs/` as a real
  directory instead of linking the shared one, which breaks two things:
  - a preset under `logs/` is not found on the remote;
  - outputs land in `src/<version>/logs/` and are not copied back.

  Fix: untrack those files, or exclude `logs/` from shipping, before the next remote sweep. For this check I used a
  copy of the preset under `presets/`, since deleted.
