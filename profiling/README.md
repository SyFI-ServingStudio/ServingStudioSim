# ServingStudio Sim Profiling (L1)

The **L1 cost layer**: the source of truth for "how long does one kernel take on
one GPU". The Rust simulator never measures a kernel itself — it asks this Python
package for a cached time, and this package either returns a stored measurement
or (when allowed) runs the real kernel on a real GPU to produce one.

This is the practical, code-matching reference. For the layer overview see
`doc/detailed_design/L1.md`. If this file disagrees with the code, the
code wins — open an issue.

## Two halves: measure (L1a) vs. cache+serve (L1b)

The package is split by responsibility, and the split is strict:

- **L1a — measurement.** `runners/` + `profilers/`. Given concrete kernel
  arguments, allocate tensors, launch the kernel on a GPU, time it, and return a
  `Metrics` dataclass. Knows nothing about SQLite, caching, or who asked.
- **L1b — cache + serving.** `db/`, `facade.py`, `perf_api.py`, `exec/`. Owns the
  SQLite cache, the `(kernel, backend)` registry, the public query API, the
  JIT-profiling policy, and the subprocess execution that drives L1a runners.

A runner returns `Metrics` and nothing DB-shaped. L1b owns persistence and
query policy. Keep that boundary: it is why a runner can be developed and tested
without a database, and why the cache can be reorganized without touching kernels.

## What the upper layer gets / what the lower layer must provide

**Exposed upward** (the entire public surface is `profiling.perf_api`):

| Symbol | Purpose |
|---|---|
| `get_<kind>_times(specs, *, backend, gpu_name=None, force=False)` | Batch query: cached `Metrics` per spec, or `MissingEntry` on a miss. |
| `count_missing_<kind>(specs, *, backend, gpu_name=None)` | Read-only dry run: how many specs are not cached. Never profiles. |
| `enable_jit_profiling()` / `disable_jit_profiling()` | Process-wide toggle: may a cache miss trigger a real GPU run? |
| `get_current_gpu_name()` | Resolve the CUDA device-0 name used as the DB key. |
| `get_db_metadata()` / `get_profiler_versions(...)` | Schema + provenance for run manifests. |

The `get_<kind>_times` / `count_missing_<kind>` names are **generated** — one
pair per registered kernel kind (see "Adding a kernel"). Callers do not hand-write
wrappers.

**The Rust simulator** is the primary caller. `simulator/kernel/bridge`
imports `profiling.perf_api` over PyO3 and calls `get_{kind}_times(specs,
backend=, gpu_name=)`, deriving the function name with `format!("get_{kind}_times")`.
This is why `KernelKind` strings must match exactly across the boundary (below).

**Required from below** (only paid when an actual measurement happens):

- One or more **idle GPUs** (`exec/local.py:find_idle_gpus` reads `nvidia-smi`).
  Host workers receive those indices through `CUDA_VISIBLE_DEVICES`; container
  workers receive **UUIDs** (`exec/local.py:gpu_uuids_for_indices`). The index is
  only meaningful in the device view the process that read it could see, and the
  container runtime has a different one — under a device cgroup (Slurm's
  `ConstrainDevices`) the allocated card enumerates here as index 0 while
  `dockerd`, outside the cgroup, resolves `--gpus device=0` to the host's first
  card. Passing the index across silently profiles GPU 0 instead: concurrent
  workers pile onto one card, and the idle check that cleared the allocated card
  never sees it. Resolution raises rather than falling back to the index.
  The same UUIDs also go into the container's `CUDA_VISIBLE_DEVICES`, because a
  rootless Podman inside a Slurm job ignores `--gpus` and exposes every job GPU.
  Each worker reports the UUIDs it saw (`gpu_uuids` in its output), and a chunk
  whose worker saw anything but the reserved cards fails and stores nothing
  (`exec/local.py:worker_gpu_mismatch`).
- The **backend's runtime libraries** — torch, FlashInfer, Triton, NCCL/NVSHMEM —
  available in the selected subprocess interpreter. These are imported **lazily
  inside the worker subprocess**, never in the simulator/main process.
- The `profilers/` timing primitives (`Timer.cupti`, `Energy.perf`, the CUPTI
  C++ extension).

Every profile env runs its workers in an image
(`profiling/container/images.py`, `profiling/container/README.md`): build them
with `just profile-container-build`, and a worker whose image is missing fails
with the command that builds it. The CUDA 13 images also run on an older
datacenter driver: the CUDA base image carries the forward-compatibility
libraries (`/usr/local/cuda/compat`), which the NVIDIA container runtime uses
when the host driver predates the image's CUDA (seen on driver 570, CUDA 12.8).

`VIBESIM_PROFILE_RUNTIME=host` runs each env on the host interpreter its
registry entry names instead, for debugging against a local build. Those rows
carry the same DB key as the image's, so compare them against the image before
keeping them. The host setups follow.

`vllm_env` on the host is the materialized vLLM reference engine
`reference_engines/vllm/src` (`just ref materialize vllm`, or
`$VIBESIM_VLLM_FORK_ROOT`) and its own `.venv`, built as
`alignment/profiler/README.md` describes. The worker drops inherited
site-packages from `PYTHONPATH`, so the project Torch cannot shadow the venv's
own build.

`deepinfer_env` has no host setup: DeepInfer publishes no image and nothing installs it on
a host, so it runs only in its reference-engine image (`just ref build-image deepinfer`),
under the default container runtime or `VIBESIM_PROFILE_RUNTIME=in-image`.

`flashinfer_kda_env` on the host is a venv at `~/profile_envs/flashinfer_kda` (or a
symlink to it) for the `kda_chunk_prefill` `flashinfer_*` backends. FlashInfer's
Blackwell KDA prefill kernels are only on its main branch, and they need Torch
cu130, CuTe DSL >= 4.7 and a CUDA-enabled TVM with TIRx, so neither the project
venv nor `vllm_env` can host them. `profiling/exec/flashinfer_kda_env.sh [DIR]`
builds it from a pinned, hash-checked FlashInfer nightly. TIRx compiles its
kernels with the CUDA 13 `nvcc` on `CUDA_PATH`/`PATH`; FlashInfer's JIT cache
follows `FLASHINFER_WORKSPACE_BASE` (default `$HOME`).

`causal_conv1d_env` serves the `gdn_causal_conv_prefill` `dao_channellast`
backend. It runs the project interpreter with one extra import directory,
`~/profile_envs/causal_conv1d` (a symlink to a disk with room is fine), that
holds Dao-AILab `causal-conv1d` 1.7.0 from its prebuilt release wheel. The
wheel is built against the project Torch (2.10, CUDA 12, cxx11 ABI) and ships
SASS for sm_75 through sm_120, so it needs no venv or compiler. After a project
Torch upgrade, install the wheel built for the new Torch instead:

```bash
uv pip install --python .venv/bin/python --no-deps --target ~/profile_envs/causal_conv1d \
  https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

Rows record `causal-conv1d <version>` as `backend_version`.

`Timer.cupti`'s duration path is a two-pass GPU-active-time measurement. It
first records 10 real callable launches, computes
`ceil(min_duration_ms / estimate_mean_ms)`, then records exactly that many
launches in one uninterrupted CUPTI activity window. The default budget is
300 ms, and 2000 ms more when the kernel ran into the power cap or the GPU was too
idle to tell; 10,000 launches at most. `cycle` rounds the count up to whole rounds of
a callable that goes round several inputs.
By default, both passes run a
read-only reduction over a 64 MiB (or
`2 × reported L2`, whichever is larger) FP32 tensor before every logical
callable launch. Before 2026-09-25 the L2 size was read from a misspelled
Torch attribute and always fell back to 64 MiB, so rows profiled earlier on a
GPU with more than 32 MiB of L2 (H100, H200, B200) carry a warm-cache bias;
refill such rows with `--force` before trusting small-kernel timings. The reduction's CUPTI records validate ordering but are
excluded from the callable time. This clean-line displacement avoids the dirty
writeback artifact of memset/`zero_()`; it remains a cold-ish preconditioner,
not a hardware invalidate. `Timer.cupti(clear_l2=False)` is the explicit
warm-cache diagnostic escape hatch. Keeping the formal workload in one window
is intentional: periodic CUPTI restart gaps materially change the power/clock
state of sustained GEMMs. Fixed `rep` remains the explicit median-of-three
escape hatch. This is distinct from `Energy.perf`'s 500 ms minimum
wall-clock/NVML window.

That energy window is **off unless asked for** — `VIBESIM_PROFILE_ENERGY=1`, or
`--energy` on `python -m profiling run` / `measure`, or the launcher's
`energy: true`. It is a second measurement loop per spec and the largest single
cost in a cache fill, while nothing in the timing path reads `energy_j`. Rows
measured without it record `energy_j = 0.0`, which means "not measured"
everywhere in this codebase; see `launcher/README.md` for the `energy:` key and
the `VIBESIM_REQUIRE_ENERGY` guard that stops such a row reaching a run that
asked for energy.

## First-class Analyzer resources

`python -m profiling run ... --output-dir X` and `... measure ... --output-dir X`
generate first-class Analyzer resources without requiring any conversation backend:
direct development runs write the same `kernel-profile.meta.json` (`kp_<uuid>`) /
`kernel-measurement.meta.json` (`km_<uuid>`) resource identity. A managed kernel
job registers with `analyzerResourceId` before any official artifact is written; the
Analyzer later reads the metadata as its discovery source of truth.

GPU provenance is owned by the execution layer (`local_worker` → `ChunkResult`):
the worker reports the physical GPU it ran on; the requested cache key keys the DB
row. The requested cache key and the GPU must resolve to the same catalog SKU
(gpu/spec.json exact name/aliases). This is checked on every reserved card before a
worker starts, and again on what the workers observed before a row is stored. A
cached-only job keeps its cache key and records
`provenance.source = cache_key` without fabricating an observed GPU. The metadata
records schema version, resource id, kernel kind/table/backend, metric family, GPU
cache key + observed physical name + count, mode, created time, and artifact
declarations. `get_<kind>_times` return types and the Metrics schema are
unchanged. GPU provenance is a typed per-invocation result: the internal funnel
`profiling.db.batch.execute_profile_batch` returns a `ProfileBatchOutcome`, and
the CLI reads results + provenance from the shared `facade.run_kind_times`
entry — never a process-global side channel. The legacy `run_profile_batch`
remains a thin wrapper for existing callers.

## Directory map

```
perf_api.py        Public facade. The ONLY entry point. Holds process state
                   (DB_PATH, JIT toggle); generated query fns are attached here.
facade.py          Factory that builds the generated get_/count_ fns from the
                   registry, and the read path (query → JIT-on-miss → re-query).
cli.py             `python -m profiling` — thin human/agent wrapper over perf_api.

db/                L1b core: cache, registry, schema, scheduling.
  kind.py            `KernelKind = str`. The cross-language wire string.
  args.py            `KernelArgs` base + shared `DType`. Per-kind subclasses live
                     in kernels/, not here.
  registry.py        `(KernelKind, backend) -> KernelProfilerSpec`. The authority
                     for what kernels/backends exist and how to run each.
  table.py           One SQLite table per args schema. Owns all SQL + schema.
  batch.py           `run_profile_batch`: the single funnel for all runner
                     execution (group by backend/GPU-count → pool → insert rows).
  outlier.py         `BatchOutlierPolicy` — the per-spec `batch_outlier_policy`
                     field carried by every `KernelProfilerSpec` (placeholder).
  migrate.py         Schema version/hash + `_db_metadata`.
  metadata.py        Read-only DB metadata + per-op profiler git hashes.

kernels/           One file per kernel kind. Each declares KIND + <Kind>Args and
                   calls register(...) at import. __init__ is the barrel that
                   imports them all. Mirrors simulator/kernel/kernels/ for
                   every kind the simulator consumes; a kind may exist here
                   alone while it is still only being measured.

runners/           L1a measurement. Subpackage per op family (gemm, attention,
  metrics.py         comm, norm, elementwise, idle). Return ComputeMetrics or
  exceptions.py      CommMetrics. Typed failures (OOMError, KernelLaunchFailed,
  device.py          ProfilerNotImplemented) are understood by L1b. device.py
                     holds the shared device checks, including the worker's
                     BackendSupport gate.

profilers/         Low-level timing/energy primitives used by runners
                   (Timer.cupti, Energy.perf, CUPTI kernel profiler + C++ ext).
                   Also the `measure`-verb diagnostic: measure_context (the
                   Timer.cupti seam), trend (sustained capture + summary),
                   telemetry (NVML sampler + alignment), trend_plot (figures).

measure.py         `python -m profiling measure` driver: spawns the worker with a
                   measure block, collects artifacts. Cache-free; never writes DB.
                   The worker's observed physical GPU is kept as provenance
                   (never dropped) and stamped into the measurement metadata.

artifacts.py       Immutable per-job snapshots: request/results/curve/job.meta.json
                   plus the Analyzer discovery metadata files
                   kernel-profile.meta.json (kp_<uuid>) and
                   kernel-measurement.meta.json (km_<uuid>).
gpu_catalog.py     Read-only gpu/spec.json resolution (exact case-insensitive
                   name/aliases → canonical SKU); used to fail a measured job
                   whose requested cache key vs observed physical GPU mismatch, and
                   to stamp resolved canonical names into metadata, and to
                   resolve a GPU's vendor and compute capability for
                   BackendSupport. Kernel
                   times never come from it.

exec/              How a runner actually runs. GpuPool/GpuChunk contracts,
  pool.py            LocalGpuPool (spawns a worker subprocess per chunk),
  local.py           the ProfileEnv registry (which interpreter), the JSON
  local_worker.py    process-boundary payload schema, and a RemoteGpuPool stub.
  env.py / payload.py / remote.py
```

## The two paths

Everything flows through `perf_api`. There are exactly two internal paths.

**Read path — `get_<kind>_times`** (`facade._get_times`):

1. Resolve `gpu_name` (explicit arg, else auto-detect via torch).
2. `find_kernel_profiler_spec(kind, backend)` → `Table(spec, DB_PATH).query(...)`.

Set `VIBESIM_PROFILE_DB` to an absolute directory path to isolate a simulation
or timing-predict run's profile database, including its demand-driven JIT writes.
The default remains `profiling/profile_db/`; an explicit kernel-profile `--db`
overrides the environment selection. Preserve source databases when reproducing
historical results and record the selected database with the experiment.
3. Hits return `Metrics`; misses return `MissingEntry`.
4. If there are misses **and** JIT is enabled, call `run_profile_batch` to fill
   them, then re-query. With `force=True`, skip the first query and re-profile
   every spec. `force=True, persist=False` (the CLI's `--fresh`) re-profiles the
   same way but passes `db_path=None` down to the batch, so nothing is inserted
   and the freshly measured `Metrics` are returned directly instead of re-read.
   `count_missing` uses `Table.exists` and **never** profiles.

**Profile path — `run_profile_batch`** (`db/batch.py`), the single runner funnel:

1. Validate + coerce each spec into typed `KernelArgs` (`coerce_args`).
2. Group specs by `(backend, gpu_count)`. `gpu_count` comes from the spec's
   `gpu_count_fn` (e.g. all-reduce needs `num_gpus` real GPUs); default is 1.
3. Ask the `GpuPool` (default `LocalGpuPool`) for chunks; round-robin specs onto
   them; run chunks (threads coordinate the blocking subprocesses).
4. `LocalGpuChunk.run` writes the chunk payload to a temp JSON, sets
   `CUDA_VISIBLE_DEVICES`, applies the selected `ProfileEnv`'s ordered Python
   and shared-library paths, and spawns `python -m profiling.exec.local_worker`
   in that environment. The worker first checks the real device against the
   backend's declared `BackendSupport`: its vendor and its CUDA compute
   capability (`runners/device.py`). When it fails, the worker refuses every spec
   of the chunk without loading the runner; runners do not repeat the check and
   keep only shape-dependent ones.
   Otherwise it lazy-loads the registered runner via `RunnerRef`, executes each
   spec, and writes JSON results back.
   Each worker gets `floor + specs × per_spec` seconds of wall clock
   (`VIBESIM_PROFILE_CHUNK_TIMEOUT_FLOOR_S`, default 900, covers container start,
   rank init and JIT; `VIBESIM_PROFILE_SPEC_TIMEOUT_S`, default 5). The per-spec
   bound is 10× the slowest measured: mega MoE fills of 40 chunks × 68 specs
   (Slurm 22917) and 17 chunks × 431–494 specs (22920) took at most 0.50 s of
   chunk wall clock per spec, start-up included (about 20 s per chunk). A
   500-spec chunk thus gets 57 min, inside a 2 h job. Raise either variable for
   a kernel whose specs are slower. Past it the worker is killed (a container by its name),
   every spec of the chunk fails with an error naming the chunk's first and last
   spec and the elapsed time, and the batch goes on with the other chunks.
   Multi-GPU runners hand rank 0's result back over a pipe; the launcher reads it
   while the ranks run (`runners/comm/_launcher.py` `_spawn_and_collect`), so a
   result of any size cannot block the join.
5. Require every successful worker result to report its observed physical GPU,
   validate all observations against the requested cache key, then persist the
   rows through `Table.insert`. Failed specs retain their worker error in one
   grouped log per backend (warning for a partial batch, error when all specs
   fail), rather than resurfacing later as anonymous cache misses. With no
   successful worker observation, returned provenance remains cache-key-only.

The main/simulator process therefore **never imports torch or a runner**: the
registry holds lazy `RunnerRef`s, and the heavy import only happens in the worker
subprocess after a GPU has been reserved.

## The registry contract (the spine)

A `KernelProfilerSpec` is one row binding a `(kernel_kind, backend)` pair to
everything L1b needs: the `args_schema`, the lazy `runner_ref`, the SQLite
`table_name`, the `metric_family` (compute vs. comm), the required
`batch_outlier_policy` (a `BatchOutlierPolicy`), the `subprocess_env`, and an
optional `gpu_count_fn`. Per-kernel modules call `register(...)` at import;
`registry._ensure_loaded()` imports the `kernels` barrel once on first access,
then validates the whole set.

Three identifiers must stay equal for the cross-language facade to resolve, and
the registry validator enforces it:

```
KernelKind  ==  table_name  ==  Rust KernelSpec::KIND
   e.g.  "single_gemm"
→ Python exposes get_single_gemm_times / count_missing_single_gemm
→ Rust calls   format!("get_{kind}_times")  → "get_single_gemm_times"
```

`KernelArgs` field names are a triple contract: they are the **runner kwargs**,
the **DB key columns** (in declaration order), and the **public spec dict** keys.
`backend` and `gpu_name` are routing/identity, not args — they stay out of the
schema and are passed as separate kwargs / DB columns.

## DB shape

One table per args schema, keyed `UNIQUE(gpu_name, backend, args_hash)`: `args_hash`
is an 8-byte hash of the args columns as SQLite stores them, and the args stay in
their own columns. Re-profiling the same key overwrites the measurement +
provenance columns (and clears the outlier flag); key columns are never updated.
Metric columns are a table-level contract chosen by `metric_family`:

- **compute** → `time_ms, tflops, memory_bandwidth_gbps, energy_j`
- **comm** → `time_ms, algbw_gbps, busbw_gbps, energy_j`
  (`message_size_bytes` is an **args/cache-key** column, not a measured result —
  the simulator derives moved bytes from `busbw × time`.)

The profile DB is the directory `profiling/profile_db/`, one SQLite file per kind
(`<kind>.db`, `profiling/db/layout.py`): the kind's table, the `_profile_run` rows
its rows reference, and its own `_db_metadata`. Every query reads one kind table
(joined with `_profile_run`), so no query spans files, and a run's `run_key` is a
hash of its contents, so the same run copied into several files is one row. One
file per kind keeps every tracked file far under GitHub's 100 MB limit, and a
commit stores new versions of only the kinds whose rows changed. A kind measured
for the first time creates its file, which `git add` must pick up.

The files are tracked in git, so each stores each repeated value once (schema v3,
`profiling/db/storage.py`). A row's provenance — profiler git hash, CUDA, driver
and backend versions — is a `run_key` into `_profile_run`; `profiler_run_at` and
`created_at` are epoch seconds. The backend version ends in the image that
measured the row (`image vllm:<inputs hash>`), whose hash covers the engine's base
and patches; a derived image adds its own suffix. A row measured where there is no
image manifest says `image unknown`. Readers still get the v2 columns: `Table.rows_for`
and `storage.logical_select(conn, table)` join the run and render the timestamps.
Ad-hoc SQL does the same:

```sql
SELECT t.*, r.profiler_git_hash, datetime(t.profiler_run_at, 'unixepoch')
FROM single_gemm t JOIN _profile_run r USING (run_key)
```

An args field added to a kind that already has rows is declared with
`optional_arg(same_as=...)` (`profiling/db/doc.py`), last in its schema: unset
(or equal to `same_as`) it is stored NULL and left out of `args_hash`, so
existing rows keep their keys and no migration runs. The table gains the
nullable column, appended, only when a row first sets it; readers of a table
without it treat it as unset, and `merge-db` merges a table with it and one
without. Example: `kv_cache_append.head_dim_v` (`same_as="head_dim"`).

A DB an older checkout wrote (schema v2) is refused by readers until
`python -m launcher kernel-profile migrate-db <path>` upgrades it in place; the
upgrade keeps every row and id and then VACUUMs the file.

## Adding a kernel

Normally one new file: `kernels/<kind>.py` declaring `KIND`, a frozen
`<Kind>Args(KernelArgs)`, and a `register(KernelProfilerSpec(...))` call (which
must pass `batch_outlier_policy=...`); then add
`from . import <kind>` to `kernels/__init__.py`. The generated `get_<kind>_times`
/ `count_missing_<kind>` appear automatically — do **not** hand-write wrappers in
`perf_api.py`. The matching runner goes under `runners/<family>/` and is wired
lazily via `RunnerRef`. Full end-to-end procedure (Python + the Rust `KernelSpec`
side): skill `top-add-kernel`; the Python registration alone is skill
`impl-register-kernel`. To fill/refresh rows for an existing kernel: skill
`operate-profile-existing-kernel`.

## Timing a compiled graph on Trainium2

`compiled_decoder_graph` has no rows yet, and the runner has not run on a Trainium host. Nine rows make the
first deployment usable: Llama 3.1 8B at TP4 (one chip), 512 tokens of context, 128 request slots, 6782 KV
blocks of 32 tokens.

| Graph | Buckets | Rows |
|---|---|---|
| prefill | 512 tokens | 1 |
| decode | 1, 2, 4, 8, 16, 32, 64, 128 requests | 8 |

The arch `llama3_vllm_neuron_tp` with `tp_size: 4`, `block_size: 32`, `kv_blocks: 6782`, `prefill_token_buckets: [512]`
and these decode buckets reads exactly these rows; `timing-predict --dry-run` of it lists the ones still missing.
They take eight engine runs, each of which compiles its programs. On the Trainium host, build the image, then
run the rest inside it from the checkout:

```bash
just profile-container-build vllm-neuron

python - > specs.json <<'EOP'
import json
shared = dict(max_model_len=512, max_num_seqs=128, kv_blocks=6782, block_size=32, num_layers=32, hidden_size=4096,
              num_heads=32, num_kv_heads=8, head_dim=128, intermediate_size=14336, vocab_size=128256, tp_size=4, dtype="bf16")
graphs = [("prefill", 512)] + [("decode", 2**i) for i in range(8)]
print(json.dumps([dict(phase=phase, bucket=bucket, **shared) for phase, bucket in graphs]))
EOP
export VIBESIM_PROFILE_RUNTIME=in-image
export VIBESIM_PROFILE_CHUNK_TIMEOUT_FLOOR_S=28800         # eight engine starts with compilation; the default is 900
export VIBESIM_COMPILED_GRAPH_CHECKPOINT=/path/to/Llama-3.1-8B
export VIBESIM_COMPILED_GRAPH_ARTIFACTS=/path/to/artifacts
python -m profiling run compiled_decoder_graph --backend vllm_neuron --gpu-name "AWS Trainium2 LNC2" --specs specs.json
```

Keep with the rows: the artifacts directory (per run the raw runtime profile, its JSON export and `engine.json`),
the engine's log with its compiled graphs and KV pool size, `neuron-ls -j`, the driver and package versions, and
the host's load. Time the host side of a step in the same runs (inputs built and copied before the graph, sampled
tokens read after it): it is outside the graph, and the simulator does not price it yet.

**The decode rows time a Torch fallback.** (Read in the engine's source, not seen in a trace yet.) The released
0.29.0.1.2.0 engine has a compiled attention kernel for decode, and Llama does not reach it at TP4. With more
than one KV head per rank (two here) the kernel needs a block table per head
(`vllm_neuron/functional/attention/attention_decode.py:12-17`, `_can_use_attention_block_kernel` in the same
file), and Llama passes one table per request (`vllm_neuron/model/llama3/model.py:907,935`), so
`attention_decode` runs its Torch fallback, `_torch_attention_decode_impl`. The rows are still right: they are
what the release does. An engine with the table changed is another backend, never a row of `vllm_neuron`.

## CLI

The supported operator surface is `python -m launcher kernel-profile`. Its
profiling commands remain thin wrappers over the `perf_api` facades and never
call runners or `run_profile_batch` directly:

```
python -m launcher kernel-profile list [--json]
python -m launcher kernel-profile query         <table> --backend <b> [--spec '{...}'] [--specs file] [--gpu-name N] [--db path]
python -m launcher kernel-profile count-missing <table> --backend <b> ...
python -m launcher kernel-profile run           <table> --backend <b> [--force | --fresh] ...
python -m launcher kernel-profile measure       <table> --backend <b> --spec '{...}' [--output-dir DIR] [--duration-s 10] [--telemetry-hz 20] [--no-clear-l2] [--cuda-graph]
python -m launcher kernel-profile merge-db LEFT RIGHT --output MERGED [--report REPORT.json] [--replace KIND/BACKEND]... [--drop-specs FILE]
python -m launcher kernel-profile migrate-db DIR
python -m launcher kernel-profile split-db LEGACY.db --output DIR [--json]
python -m launcher kernel-profile audit-provenance [--db DIR] [--json]
```

`merge-db` merges two profile DB directories kind file by kind file and
publishes the output only when no row conflicts. Either input may also be a
legacy single-file `profile.db` (from before the per-kind split), which is split
first; `split-db` converts one into a directory on its own, keeping every row
(rows whose `run_key` has no run are kept and listed) and skipping empty tables.
Every other command refuses a legacy single file.

`run` enables JIT for the call (or uses `force=True`), so it is the one CLI verb
that can launch real GPU work; `query`/`count-missing` are read-only.
`python -m profiling` remains a developer-compatible alias for these subcommands.

`--force` and `--fresh` both measure every requested spec and differ only in
whether the rows are kept: `--force` inserts them, `--fresh` inserts nothing and
reports the measurement it just took. Reach for `--fresh` to look at a kernel's
numbers — a quick re-measure, a what-if on timing knobs, an off-grid probe —
without moving the shared cache; nothing downstream can then read that number as
if it were cached evidence. Because nothing is written, `--fresh` has no row to
re-query, so its results come straight from the batch, and its reported
`missing_count` counts the specs whose runner failed in *this* run rather than
the rows still absent from the DB. Its `--output-dir` snapshot is a normal
first-class Analyzer resource, recorded with `mode: fresh`. `--fresh` remains a
cache operation in spirit (ordinary `Metrics` for a whole spec batch); `measure`
is the separate cache-free *diagnostic* for one spec's per-launch trend and NVML
telemetry.

`merge-db` reads both inputs without modifying them. It copies rows and whole
tables found on only one side and deduplicates rows whose declared
`UNIQUE(gpu_name, backend, args_hash)` identity and payload agree. The
`_profile_run` lookup table merges the same way on its content-hash `run_key`;
rows reference it by that key, never by `id`, so nothing is remapped. Both
inputs must be at this checkout's schema (run `migrate-db` on an older one
first). If the same
identity has different measurement, provenance, or outlier state, no output DB
is published: the command returns `1` and writes both versions to
`<output>.merge-report.json` for explicit resolution. Surrogate `id` and
insertion-only `created_at` do not create conflicts. Existing outputs are never
overwritten, and there is deliberately no broad `--force` policy.

`--replace KIND/BACKEND` is for a backend measured again, after its image or
library changed: on every GPU RIGHT has rows of it for, RIGHT's rows take the
place of all of LEFT's; other GPUs and backends merge as above. The merge is
refused (nothing published, exit `1`) when RIGHT's rows of the group carry more
than one version, or when RIGHT lacks a spec LEFT has. A version is the row's
`backend_version` without a runner's `anchor=` note, plus `cuda_version`; rows
that record no `backend_version` count as one version, so check those yourself.
To give up a spec the new version cannot run, name it: `--drop-specs FILE` takes
a JSON list in the form of the report's `missing_specs`, and an entry that is
not missing is an error.

The report's `mixed_versions` lists every group (kind, backend, GPU) of the
result that holds more than one version, with row counts; `mixed_by_merge` marks
those this merge added one to, which the command also prints.

New measurements stamp a bare profiler commit only when `profiling/` is clean;
staged, unstaged, or untracked profiler code produces `<sha>-dirty` instead.
`audit-provenance` conservatively checks historical rows against the kernel
registrations present at their stamped commit. It is always read-only: arbitrary
Python imports/helpers can register backends as side effects, so static absence
is a diagnostic candidate rather than proof that is safe to write back. Foreign
commits and missing, unparseable, or indirect/dynamic historical registrations
remain explicitly unverifiable. The source-side dirty stamp prevents new rows
from repeating the historical problem.

Artifact-producing `run --output-dir` and `measure --output-dir` publish
`artifact.meta.json` as `kernel_profile` and `kernel_measurement`, respectively,
before GPU execution. Analyzer discovery requires that explicit kind in addition
to the resource metadata/legacy payload; it never guesses a profiling resource
from `curve.json`, `summary.json`, or managed-job metadata.

`single_gemm` uses a GEMM-local extension of the shared token axis: measured
points `m=1,2,4,8,16` precede the common `m=32..1048576` grid. Dense decode must
therefore use direct/interior small-batch samples rather than extrapolating the
first `[32,64]` segment. Other token-shaped kernels retain the shared axis.

**Rows at the power limit depend on the card.** A kernel that would draw more than
the card's limit runs at the clock the limit leaves, and that clock differs from
card to card. Measured on two B200s, four runs each about a minute apart, 2026-12-29:

| kernel | one card, largest run / smallest | one card / the other |
| --- | --- | --- |
| fused MoE, paged attention prefill, GEMM (6 shapes, 440 to 2,970 us) | up to 1.0% | up to 0.6% |
| DeepGEMM paged MQA logits (2 shapes, 1.5 and 3.2 ms) | up to 1.2% | 2.5 and 2.7% |

A difference of this size between two rows of such a kernel can be the card alone.
One earlier pair of single runs of the 3.2 ms shape was 7% apart (3,156 and
3,396 us); eleven later runs on four cards read 3,185 to 3,335 us, and the cause of
the 7% is not known. Temperature does not explain the difference between cards: in
the test above the slower card was the cooler one.

`measure` is a **cache-free diagnostic** (it never touches `profile.db`). For one
CUPTI-timed compute spec it runs a sustained ~`duration_s` capture in a single
CUPTI window, records **every** per-launch kernel duration, samples NVML telemetry
(power / SM-clock / mem-clock / util / temp / throttle) on a background thread, and
writes `runtimes.csv`, `telemetry.csv`, and `summary.json` into `--output-dir`.
When matplotlib is installed in the selected profiling environment it also
writes `runtime_trend.png` and `runtime_telemetry.png`; otherwise the summary
records each plot as skipped without invalidating the CUPTI/NVML measurement.
It reaches the kernel's callable
through the shared `Timer.cupti` seam via a process-wide `MeasureContext` set only
for this verb (see `profilers/measure_context.py`, `profilers/trend.py`) — **no
runner changes**, and the guard is inert for every other call. `--no-clear-l2`
switches from the default cold per-launch L2-displacement (matching the `profile.db`
measurement) to a warm continuous window that surfaces sustained power/clock drift.
`--cuda-graph` replays the kernel from a CUDA graph so host dispatch leaves no gap
between launches; with `--no-clear-l2` the GPU then runs it back to back, as a
graph-captured serving step does, and settles at its power-limited clock
(`gpu/measure_sustained.py` uses this for the `sustained` rates in `gpu/spec.json`).
Kernels whose runner does not time through `Timer.cupti` (e.g. comm) are rejected.
