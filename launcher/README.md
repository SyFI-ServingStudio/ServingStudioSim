# ServingStudio Sim Launcher (L7)

The **run interface**: turn a **preset** (a JSON/YAML config) into one or more
reproducible invocations of the Rust `simulator` binary. The launcher owns
everything *around* a run — building the binary, validating the config against
the binary's own schema, expanding sweeps, prebuilding the kernel cache, writing
repro metadata, spawning runs in parallel, and kicking off post-run analysis. It
contains **no simulation logic**; the Rust binary does the actual work.

This is the practical, code-matching reference. For the layer overview see
`doc/detailed_design/L7.md`. If this file disagrees with the code, the code wins.

## What it exposes / what it requires

**Exposed upward** — two equivalent surfaces:

- **CLI** (`python -m launcher`, see bottom) for humans, skills, and tests.
- **Importable API** (`launcher/__init__.py`) for callers that construct runs in
  process: `load_schema`, `validate_params`, `expand_sweep_params`,
  `normalize_params`, `build_cli_command`, `run_single`, `run_sweep`. Per design
  INV-1, *everyone* goes through `launcher.schema` rather than hand-rolling argv —
  this is the single place a preset becomes a command line.

**Required from below:**

- A buildable **`simulator` Rust crate**. The launcher shells `cargo build`, and
  on success runs `simulator list-params` to discover the **param schema** — the
  launcher never hardcodes param data (it is Rust-authoritative).
- The PyO3 env the binary needs to embed Python (it calls L1 `profiling.perf_api`
  for kernel times). `exec._build_subprocess_env` wires `LD_LIBRARY_PATH` /
  `PYTHONHOME` / `PYTHONPATH` so callers never set them by hand. `cargo_build`
  also pins `PYO3_PYTHON` to the interpreter running the launcher, so build-time
  linking and the embedded runtime cannot silently select different Python ABIs.
- For real runs: GPUs + a warm/warmable `profile.db` (the launcher prebuilds it).
- Optionally the standalone **`analyzer`** crate + its Python renderer (post-run
  analysis is best-effort; a missing analyzer never fails a run).

## Managed Agent Callbacks

Agent processes provide a short-lived capability context via
`VIBESIM_MANAGED_JOB_CONTEXT`, falling back to `VIBESIM_MANAGED_RUN_CONTEXT`
only when the preferred variable is empty. Both simulation and typed jobs use
this precedence. A configured but unreadable or invalid context is fatal;
commands never silently become unmanaged after such a failure.

The context remains schema version 1. An absent `managed_jobs_api` selects the
legacy `/api/internal/managed-runs` or `/api/internal/managed-jobs` callback
family. The explicit value `"agent-v1"` selects
`/api/agent/v1/internal/jobs` for all four kinds: simulation, timing prediction,
kernel profiling, and kernel measurement. Other values, including null, fail
before any HTTP request. The Agent backend owns the context and its capability.

Register at the selected prefix's `/register` before creating official
artifacts. Post lifecycle status to `/{job_id}/status` under the same prefix.
The client never switches endpoints after an HTTP failure: the server may
already have accepted the request. It checks approved output paths and retains
existing status deduplication. Descriptor and summary fields remain transmitted
for compatibility but are currently ignored by the Agent server; Analyzer owns
the numerical results.

Without a context, developer commands remain local and simulation writes its
stable development metadata. Existing workspace copies retain their old
launcher clients after an image rebuild, so the backend must retain legacy
callbacks until those copies are migrated.

## Directory map

```
__main__.py    CLI entry. Thin dispatch only: parse argv, apply --override,
               build once, then validate → expand → (dry-run | cache-report |
               kv-report | run_single | run_sweep). No sim logic.
alignment.py   Explicit alignment stage entry: sim, profile, timing-predict, and
               analyze. No stage implicitly starts the next one.
alignment_campaign/
               The layer above those stages: drive a whole matrix of alignment
               cases from a declarative pack. Fans ONE phase out over N cases;
               never chains phases. See its own README.
golden.py      The per-GPU golden store (`tests/golden/<metric>/<gpu>.json`),
               shared by `pytest --update-golden` and campaign `--record`.
timing_predict.py
               Offline per-building-block timing prediction from a minimal
               YAML/JSON config; bypasses deployment schema expansion and DES.
__init__.py    The importable public API (re-exports from schema/ + sweep).

schema/        The single source of param truth on the Python side. Per-param
  __init__.py    DATA is Rust-authoritative; this package is the LOGIC over it.
  loader.py      Read target/<build>/deployment_schema.json into a `Registry`;
                 walk a concrete config tree against it (`iter_slots`,
                 `unknown_keys`). Knows the fixed tree skeleton.
  validate.py    Static preset validation → list of human-readable errors.
  expand.py      sweep → cartesian product → derived → constraints → ${name}
                 substitution → normalize (coerce + defaults) → log_dir template.
  expr.py        Sandboxed `derived`/`constraint` evaluation (asteval + an ast
                 grammar gate that stays in lock-step with it).
  argv.py        Concrete config tree → config file on disk + [binary, sub, path].

binaries.py    Where the simulator/analyzer/schema live: `target/<build>/`, or a
               prebuilt, source-pinned set under `VIBESIM_BIN_DIR`.
source_stamp.py
               `.source-stamp.json`: git provenance for a tree shipped without
               `.git` (read by `metadata.save_git_snapshot` and profile.db rows).
remote/        `--remote NAME`: run a command on another machine and copy the
               results back (see Remote execution below).
  config.py      remote.yaml lookup and validation, `--remote-set`.
  transport.py   Local or ssh (BatchMode, shared connection) commands and rsync.
  source.py      The shipped file list, its version, venv key and stamp.
  layout.py      The remote workdir layout.
  launch.py      direct (setsid) or Slurm (sbatch) jobs: submit, poll, cancel.
  image_send.py  Send a profiler image: only the layers the remote lacks.
  node.py        The remote side: build a version, run one job, prune.
  run.py         The sending side: plan, register, ship, run, relay, copy back.
exec.py        cargo_build (+ schema discovery, INV-8), the PyO3 subprocess env,
               supervised stage adapters, `run_analysis`, and the measured-profile
               `run_alignment_analysis` handoff.
sweep.py       Top-level flow: `run_single` / `run_sweep`. Resume markers,
               resource-scheduled parallel launch, sweep-axis aggregation contract.
cache_build.py Prebuild profile.db per unique cache key, sequentially (INV-3),
               so parallel runs don't race the GPU / SQLite. `--cache-report`.
               Then one trace cache per distinct trace (`build-trace-cache`).
kv_report.py   `--kv-report[-json]`: the binary's structure-only `kv-cache` report
               per distinct candidate.
weight_report.py `--weight-report[-json]`: the binary's structure-only `weights`
               report per distinct candidate (same plumbing as kv_report.py).
kernel_listing.py  `export`: what one iteration of a preset's model launches.
memory_layout.py   `export --layout`: a static address for every buffer of one rank.
metadata.py    Repro metadata written BEFORE spawn (INV-2): preset.json,
               git_snapshot/, raw/params.json, command.txt, manifest.json.

process/       The only child-process lifecycle implementation.
  spec.py        Typed process input/result; root exit is distinct from stage success.
  supervisor.py  New-session spawn, pidfd root wait, process-group cancellation,
                 regular-file output, leaked-descendant detection.
  leases.py      Cross-launcher shared/exclusive resource leases (`flock`).
  journal.py     Atomic `.launcher/` stage state and process identity records.
  artifacts.py   JSON/parquet/render/trace completion contracts.
  markers.py     The `.complete` marker (INV-5): written only after a zero exit,
                 replaced atomically. A claim about exit status, not artifacts —
                 each caller pairs it with its own artifact validator.

workflow/      Explicit stage topology and in-process resource scheduling.
  plan.py        Stage DAG; `--no-analyze` removes optional analysis nodes.
  scheduler.py   Separate simulation and analysis concurrency budgets.
```

## The pipeline (one batch, start to finish)

`__main__.main` is the spine; everything below it is a stage:

1. **Build once** (`exec.cargo_build`). Compiles `simulator`, then runs
   `list-params` → `target/<build>/deployment_schema.json`. Schema discovery is
   *part of* the build (INV-8), so the schema always matches the just-built binary.
   Even `--dry-run` builds, because it validates against this schema.
2. **Load schema** (`schema.loader.load_schema`) → a `Registry`. Absent file =
   `SchemaNotFound` with build instructions, never a Python fallback.
3. **Per preset:** apply `--override`, pop launcher-only keys (e.g.
   `analyze_subjects`), then **validate** (`validate_params`) → **expand**
   (`expand_sweep_params`) → **normalize** (`normalize_params`) → **template the
   log_dir** (`_format_log_dir`). Output: a flat list of concrete config trees.
4. **Guard:** reject duplicate `log_dir`s across the whole plan
   (`validate_unique_log_dirs`).
5. **Branch:** `--dry-run` prints the expanded configs and stops; `--cache-report`
   probes coverage and stops; `--kv-report` prints KV capacity and stops;
   `--weight-report` prints the weights and stops;
   otherwise hand off to `sweep`.
6. **Run** (`sweep.run_single` / `run_sweep`): ensure cache → simulate → validate
   raw artifacts → optional analyzer compute/render/trace → finalize. A sweep
   schedules simulations and analysis independently instead of making one
   semaphore own every kind of work.

### Process and stage completion

Every launcher-owned child enters through `process.ProcessSupervisor`; there is
no simulator-specific runner or analyzer-specific reaper. One stage gets one new
session/process group. Its stdin is `/dev/null` unless explicit bytes are supplied,
and combined output is inherited or written directly to a regular file. A pipe is
never the stage's output sink.

The completion terms are intentionally separate:

1. **Process exited:** the root PID became readable through Linux `pidfd` and was
   reaped (a centralized root-PID poll is the portability fallback).
2. **Process group settled:** no descendant remains in the stage's process group.
   A remaining descendant is terminated and makes the stage fail, even when the
   root returned zero.
3. **Stage succeeded:** root exit zero, no leaked descendant, and the stage's
   artifact contract passes.
4. **Run completed:** every required stage succeeded and `Finalize` atomically
   wrote `.complete`. Analyzer stages remain best-effort, but their own journal
   records still say `SUCCEEDED` or `FAILED` truthfully.

This makes a renderer grandchild inheriting stdout harmless to root completion,
while still detecting that the child tree did not shut down cleanly. Cancellation
and timeout send `SIGTERM` to the entire process group, then bounded `SIGKILL`.

### Stage graph, resources, and crash state

The per-run graph is

```text
EnsureCache → Simulate → ValidateRawArtifacts
                              ├→ AnalyzeCompute → Render
                              └→ AnalyzeCompute → Trace
                                      Render + Trace → Finalize
```

`--no-analyze` removes `AnalyzeCompute`, `Render`, and `Trace`, after which
`ValidateRawArtifacts → Finalize`. BuildSimulator and BuildAnalyzer are batch
stages before this per-run graph.

`--no-plot` removes only `Render`, so `Trace → Finalize`, and the sweep skips
its aggregate render too. Every run still gets its reports, payloads and trace,
which the Analyzer UI reads. PNGs are the largest cost of a big grid: on a
640-run Llama-3-8B sweep the renderer took ~22 CPU-s per run (16 forked
matplotlib workers, 50 figures) against ~3 CPU-s for the simulation, 73% of the
sweep's CPU, and `--no-plot` halved the sweep's wall time. Draw one run
afterwards with `python analyzer/python render <run log_dir>`.

Two concurrency mechanisms have different ownership:

| Resource | Lease | Meaning |
|---|---|---|
| Cargo target | exclusive | all build profiles share one target/build lease |
| `profiling/profile_db/` | exclusive for cache/predict, shared for simulation | no JIT/SQLite writer races; warm simulations may overlap |
| concrete `log_dir` | exclusive | two launcher instances never write one run concurrently |
| simulation slot | in-process semaphore | bounds active simulator roots |
| host memory | in-process memory gate | a run starts only if the host keeps a reserve after it (below) |
| analysis slot | independent in-process semaphore | renderer/trace load does not consume simulation capacity |

A run takes its simulation slot first, then its `log_dir` lease, and only then
writes its setup, so a sweep holds about `--parallelism` leases (open files),
not one per pending run; an already complete run is skipped without a slot.
Its journal, config, metadata, validation and `.complete` writes run in a
thread pool, off the event loop, so exits are noticed at once on a slow disk;
the journal is not fsync'd (`process/journal.py`).

**Memory gate** (`workflow/memory.py`). `--parallelism` counts runs, not
bytes: on 2026-12-03, 240 AgentX runs at ~7 GB private memory each hung a
1.5 TB swapless host. A sweep's run therefore also waits, after its slot, until
`MemAvailable - (what running runs may still grow to) - its estimate >= reserve`.
A run's estimate is 1.1x the largest private (`RssAnon`) peak of a finished
successful run with the same deployment and trace files, sampled every 2 s;
before one finishes, `VIBESIM_RUN_MEM_GB` (default 8) or a running peak if
larger. The reserve is `VIBESIM_MEM_RESERVE_GB` (default max(16 GB, 5% of
MemTotal)). The first run always starts; `VIBESIM_MEM_GATE=off` disables the
gate. It runs wherever the sweep runs, so a `--remote` sweep is gated by the
remote host's memory. A held sweep prints `[memory] holding runs: ...` at most
once a minute.

**Launch order** (`--order`). A sweep launches its pending runs
`longest-first` (default): sorted by `duration_ms x max_concurrency`, largest
first, ties in expansion order, so the biggest runs do not start last and form
the batch's tail (replaying a 593-run batch's measured walls, makespan at
`--parallelism 240` 2636 -> 2425 s). `--order given` keeps expansion order.
Outputs and the sweep manifest do not depend on the order.

Cross-launcher leases use `fcntl.flock`; lock-file presence is never treated as
ownership, so kernel cleanup after a crash is authoritative. Per-holder JSON is
diagnostic only. Cache prebuild re-runs the read-only missing-row probe *after*
acquiring the exclusive DB lease; a waiting launcher skips `build-cache-only` if
the first launcher has already filled the rows.

Each run persists `.launcher/run_state.json` plus
`.launcher/stages/<stage>.json` using same-filesystem temp+replace. A stage record
contains attempt/state timestamps, launcher PID/host, root PID/PGID, argv,
resources, exit code, descendant-leak flag, validated artifacts, and an error.
States are `PENDING`, `WAITING_RESOURCE`, `RUNNING`, `EXITED`, `VALIDATING`,
`SUCCEEDED`, `FAILED`, or `CANCELLED`.

## Preset shape

A preset is a **nested config tree** plus up to three launcher control blocks.
The tree skeleton is fixed launcher knowledge; the *fields* inside each node come
from the Rust schema.

```yaml
deployment: unified              # required; selects which pool roles exist
workload:                        # run-global workload params
  trace_files: ["trace/smoke.csv"]
  input_file_format: text-generation-independent
  arrival_mode: trace_timed
io:                              # run-global output + logging
  log_dir: "logs/tp{tensor_parallel}"   # {name} drops a sweep value into the path
pools:
  main:                          # role name (fixed by the deployment)
    groups:
      - gpu: "NVIDIA H200"
        replicas: 1
        arch:                    # provider tag + its own params
          type: llama3_dense_tp  # the TP arch — it is what exposes tp_size
          model_config: model/config/llama3_8b.json
          tp_size: ${tensor_parallel}   # injected (typed int) by the sweep below
        worker:                  # sibling provider tag + its own params
          type: whole_prompt

sweep:                           # optional: independent dims → cartesian product
  tensor_parallel: [1, 2, 4]
# derived: and constraints: are also available — see the worked example below.
```

- **Where params are legal** is decided by `deployment` → pool roles → each
  group's `arch.type` / `worker.type` (the "contract" + provider tags). Run
  `python -m launcher list-params --human` to see every legal field.
- **Unknown keys anywhere are rejected** (`unknown_keys`): a Rust tagged enum
  silently ignores unknown fields, so arch/worker typos must be caught here.

### Sweeps: `${name}` placeholders, not list-typed leaves

A sweep is **named** in the `sweep` block and
**referenced** by placeholder:

- **`${}` varies a VALUE, never structure (params-only).** A `${name}` may only
  stand for a value leaf (scalar or list). It may **not** replace structure — the
  `deployment`, a provider `type` tag, a whole `arch`/`worker` block, or a pool —
  because the tag/shape selects which schema applies and must be statically known.
  Structural variation across runs is expressed by **separate presets** (a
  `variants` manifest, below), not by a placeholder.
- **Name sweeps/derived/compound for what they mean** (`prefill_tp`, not `ptp`):
  the name is user-facing — it surfaces in `log_dir`, as a sweep aggregation axis,
  and in validation error messages, so a meaningful name pays off everywhere.
- `${name}` as a whole leaf anywhere in the tree → typed substitution.
- `{name}` inside `io.log_dir` → string templating; a field must be a **bare
  identifier** (no `{x.attr}` / `{x[0]}` / `{x!r}` / `{x:spec}`). Dict-sweep /
  compound labels win, then the resolved value; unknown placeholders warn + stay
  literal.
- `sweep` values: a **list** is an unlabeled dim; a **dict** `{label: value}`
  gives readable per-run log dirs. Independent dims form a cartesian product.
- **Correlated columns** have two forms: `derived` (one name moving by a *formula*
  over its inputs) and **`compound`** (an explicit *tabular* zip — see below).
- `derived` / `constraints` are evaluated in a sandbox (`asteval`): names,
  numbers/strings/bools, `+ - * / // % **`, comparisons, `and/or/not`, ternary,
  and only `min`/`max`/`abs` calls. The static grammar gate rejects anything the
  evaluator can't run, so a preset never validates then silently yields `None`.

### `compound`: named zip groups (correlated columns, no cartesian blow-up)

A `compound` group zips several members so they move **together** — not as a
cartesian product. The **group name is one aggregation axis**; each labeled row
binds all its members at once:

```yaml
compound:
  tp_rate:                          # group name = one axis (ticks: fast / slow)
    fast: { tp: 4, rate: 10 }
    slow: { tp: 8, rate: 20 }
# tp_size: ${tp}, request_rate: ${rate}   →  (4,10) and (8,20), NOT a 2×2 grid
```

- Each row is `{label: {member: value}}` — same `{label: …}` shape as a dict-sweep,
  extended to multiple members. The label is the axis tick + `{tp_rate}` in log_dir.
- Members fill params via `${member}`; a group is **one cartesian factor** (crossed
  with `sweep` dims and other groups).
- Rules: every row of a group declares the **same member set**; group + member
  names are **globally unique**; every member must be **config-effective** (reach a
  config leaf, like a sweep dim). `_sweep_axes` folds members into the group axis,
  so the correlated pair is one axis, never a fake `tp × rate` grid.

### `variants`: a single-axis manifest for *structural* comparison

Different `arch.type` / pool shapes / deployments are **structure**, so you compare
them across **separate presets**, indexed by a manifest (a file with no
`deployment:`, exactly **one** named file axis):

```yaml
# arch_compare.yaml — run as `python -m launcher arch_compare.yaml`
variants:
  arch:                                  # axis name = aggregation axis (ticks dense/moe)
    dense: presets/unified_dense.yaml    # each label → a complete standalone preset
    moe:   presets/unified_moe.yaml
```

Each referenced preset keeps its own params-only `sweep`/`compound`; the launcher
runs them as one batch, tags every run's `_env` with `{arch: <label>}` (a named
axis crossed with each file's internal axes), and prefixes each run's `log_dir`
with the label so cross-file runs never collide. **Strictly one axis** — a
multi-axis manifest (which would need fragment merging) is rejected.

### `backends` / `backends_file`: per-kernel backend selection

Every kernel picks its backend from a candidate set (best-of-N keeps the fastest
at eval); the default is the model's own candidate set (`BackendDefaults`). Override it per kernel with a
`backends:` block (inline) or a `backends_file:` pointer (an external file with a
top-level `backends:` map, resolved relative to the preset). Both are **control
blocks** (schema-exempt, like `sweep:`), keyed by **role**: the pool, then
the slot's name (`<model>.<call>`, plus a suffix when an op has several kernels):

```yaml
backends_file: backends.yaml           # OR an inline `backends:` block

# backends.yaml (or the inline block):
backends:
  attn/afd.attn.prefill: [fa2, fa3]    # best-of-N over the pair
  ffn/afd.moe_expert_compute.gate_up: [deepgemm]
  ffn/afd.post_attn.tp_allreduce: ${comm_be}   # a normal sweep var (list-valued)
```

Generate the skeleton (one entry per distinct kernel role, pre-filled with the
default + annotated `kind | dtype | options | shape`) with the CLI flag:

```bash
python -m launcher <preset>.yaml --emit-backends > backends.yaml
```

`options` is dtype- AND GPU-filtered from each kernel's declared `BackendSupport`
(the single source of truth — NOT `profile.db` rows), so it lists only backends
legal for this run. A value can be a literal list or a `${name}` sweep var (a
backend candidate list cross-products with tp/ep like any axis). Role names are
shape-invariant, so one file spans a tp/ep sweep; the override is injected in Rust
at each `Kernel::build` by role name, before caches fit.

To reuse another deployment's file for the same arch, `backends_file` takes
`{path, rename}`: `rename` maps a key prefix to its replacement, or to null to
drop the keys under it, and every key must match one prefix (the longest
applies):

```yaml
backends_file:
  path: ../tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml
  rename: {"stage/pp.": "prefill/pd.", "stage/pp_activation_transfer": null}
```

Validation (below) re-enumerates per concrete run and rejects an unknown/stale
role key, a backend the kernel can't run at its dtype/GPU, or a role left
unassigned in a pool the map names (strict coverage per pool; a pool the map
does not name keeps its model's defaults). If a sweep yields runs with DIFFERENT role sets
(e.g. `tp=1` drops `tp_allreduce`), `--emit-backends` hard-rejects — split those
into separate presets. Shape-only differences are fine (marked `(varies)`).

### Worked example: every technique in one preset

A `pd` (prefill/decode) sweep that exercises a dict-sweep, a list-sweep, a
**`compound` group** (correlated per-pool KV-memory budgets), a `derived` column,
a `constraint`, typed `${name}` injection across **both** pools, a templated
`log_dir`, the PD-specific worker tags, and the launcher-only
`analyze_subjects` key (YAML form):

```yaml
deployment: pd

workload:
  trace_files:
    - trace/aime_long.csv
  input_file_format: text-generation-independent
  arrival_mode: trace_timed
  duration_ms: 20000.0
  run_to_end: true
  request_rate: 12.0

io:
  log_dir: "logs/pd_{prefill_tp}_d{decode_tp}tp_r{decode_replicas}_{kv_budget}"   # {prefill_tp}/{kv_budget} = labels; the rest stringify their values
  log_level: info

pools:
  prefill:
    placement: least-queued
    groups:
      - gpu: "NVIDIA H200"
        replicas: 2
        arch:
          type: llama3_dense_tp
          model_config: model/config/llama3_8b.json
          fp8: true
          tp_size: ${prefill_tp}
        worker:
          type: pipeline_chunked_prefill
          max_batch_tokens: 8192
          attn_gpu_memory_gb: ${prefill_mem_gb}   # from the `kv_budget` compound group
  decode:
    placement: round-robin
    groups:
      - gpu: "NVIDIA H200"
        replicas: ${decode_replicas}
        arch:
          type: llama3_dense_tp
          model_config: model/config/llama3_8b.json
          fp8: true
          tp_size: ${decode_tp}
        worker:
          type: chunked_prefill
          max_batch_tokens: 8192
          batch_policy: mix
          attn_gpu_memory_gb: ${decode_mem_gb}    # co-varies with prefill_mem_gb

sweep:
  prefill_tp:            # dict-sweep → readable labels p8 / p4
    p8: 8
    p4: 4
  decode_tp: [2, 4, 8]   # list-sweep → unlabeled, value used directly
compound:
  kv_budget:             # correlated knobs move together (one axis, ticks large/small)
    large: { prefill_mem_gb: 140.0, decode_mem_gb: 140.0 }
    small: { prefill_mem_gb: 80.0,  decode_mem_gb: 80.0 }
derived:
  decode_replicas: "16 // decode_tp"   # decode replicas track a ~16-GPU budget (replicas * tp)
constraints:
  - "prefill_tp >= decode_tp"          # prefill must shard at least as fine as decode
analyze_subjects:                      # launcher-only; popped before validation
  - throughput
  - latency
```

> **Name sweeps/derived for what they mean** (`prefill_tp`, not `ptp`). That name
> is not private bookkeeping — it surfaces verbatim in `log_dir` templates, as a
> **sweep aggregation axis**, and in validation error messages. A cryptic `ptp`
> makes every one of those harder to read; spell it out.

This expands to **10 runs** — the 2×3×2 cartesian product (prefill_tp × decode_tp ×
`kv_budget`) minus the two combos `prefill_tp >= decode_tp` rejects (`prefill_tp=4,
decode_tp=8`, for both `kv_budget` rows):

| prefill_tp | decode_tp | decode_replicas | kv_budget | log_dir |
|:----------:|:---------:|:---------------:|:-----:|------------------------------|
|     8      |     2     |        8        | large | `logs/pd_p8_d2tp_r8_large`   |
|     8      |     2     |        8        | small | `logs/pd_p8_d2tp_r8_small`   |
|     8      |     4     |        4        | large | `logs/pd_p8_d4tp_r4_large`   |
|     8      |     4     |        4        | small | `logs/pd_p8_d4tp_r4_small`   |
|     8      |     8     |        2        | large | `logs/pd_p8_d8tp_r2_large`   |
|     8      |     8     |        2        | small | `logs/pd_p8_d8tp_r2_small`   |
|     4      |     2     |        8        | large | `logs/pd_p4_d2tp_r8_large`   |
|     4      |     2     |        8        | small | `logs/pd_p4_d2tp_r8_small`   |
|     4      |     4     |        4        | large | `logs/pd_p4_d4tp_r4_large`   |
|     4      |     4     |        4        | small | `logs/pd_p4_d4tp_r4_small`   |

`${prefill_tp}` / `${decode_tp}` land as **ints** in each pool's `arch.tp_size`;
`${decode_replicas}` (a `derived` int) lands in `decode`'s `replicas`; the
`kv_budget` group's `${prefill_mem_gb}` + `${decode_mem_gb}` land in the two
workers (they co-vary, so `large`/`small` is one axis, not a 2-way cross). In
`log_dir`, `{prefill_tp}` / `{kv_budget}` resolve to their labels (`p8` / `large`),
while `{decode_tp}` / `{decode_replicas}` stringify their values — note
`{kv_budget}` is needed to keep the two memory-budget rows' dirs distinct.
Because only `fp8` + `tp_size` are `affects_cache` (the memory params are runtime,
not kernel-shaping), the
prebuild collapses these 10 runs to just the 5 distinct (prefill-tp, decode-tp)
cache keys (§Cache prebuild).

Patch any leaf from the CLI without editing the file — dotted path, JSON-typed
value:

```bash
python -m launcher pd_sweep.yaml \
  --override workload.request_rate=20 \
  --override pools.decode.groups.0.worker.attn_gpu_memory_gb=140
```

> `pd` execution is wired for the supported arch pairings listed in
> `simulator/deployment/README.md`; this
> example uses the first pairing. Schema validation, sweep expansion, cache
> grouping, metadata, and the run path all share the same concrete config.

## Validation: what's accepted, what's rejected

Validation behaves like a **compiler front-end**: anything provably illegal,
suspicious, or no-op is rejected up front with a precise message — never left to
crash in `normalize`/`expand`, and never allowed to run as a wrong or duplicate
simulation. It is **two phase-bound judgments over one shared schema walk**
(`validate._walk_schema`: deployment → unknown keys → structure → per-leaf
type/choices/required), plus a set of cross-candidate plan guards. The two
judgments differ on exactly one axis — whether a whole-leaf `${name}` placeholder
defers its check or is checked concretely.

### Parse gate (load time, `__main__`)

Before validation, the loader is strict: a preset file's **root must be a mapping**
(an empty file / `[]` is rejected, not a traceback), **duplicate keys are rejected**
(`json`/PyYAML default to last-wins — that silent drop is an error here), and the
launcher-only `analyze_subjects` must be a **list of strings**.

### Raw, pre-expansion (`validate.validate_params`)

The shared walk with placeholders **deferred**, plus the control-block checks. A
whole-leaf `${name}` is "supplied later", so its type / choice / provider-tag is
postponed to the concrete phase; only required-presence is meaningful now.

| Class | Rejected when |
|---|---|
| Tag / key | unknown `deployment`; any unknown key in the tree (an arch/worker payload typo — the Rust tagged enum can't catch it); `arch.type` / `worker.type` not advertised for the pool's contract |
| Structural | a required pool role is missing; a pool has no non-empty `groups`; a group / `arch` / `worker` is not a mapping |
| Type | a concrete leaf value is not its ParamDef type — `tp_size: "x"`, `trace_files: "a.csv"` (scalar for a list), a `bool` given an int |
| Closed set | a concrete `choices` leaf holds a value outside the set |
| Required | a no-default, non-`optional` leaf is absent (even if its whole parent block was dropped), for example the `routing` of an MoE arch; the error lists its choices |
| Structure is literal (params-only) | a `${...}` placeholder on `deployment`, an `arch.type` / `worker.type` tag, or a whole `arch` / `worker` block — structure selects the schema and must be literal; sweep the tag's params, or split variants into separate presets |
| Control-block shape | `sweep` / `derived` / a `compound` group is not a mapping, `constraints` is not a list of strings, or a `compound` row is not a `{member: value}` mapping (a wrong shape must not silently degrade to a no-op — `sweep: []` is falsy — or crash downstream) |
| Expression | `derived` / `constraints` use a construct outside {arithmetic, comparison, boolean, ternary, `min`/`max`/`abs`}, or a free variable not from sweep / compound / an earlier derived |
| Sweep hygiene | partial `${...}` inside a larger string (R1); a sweep dim / compound member that is not **config-effective** — never reaching a run config value via `${name}` or a config-effective `derived` (R2; appearing only in `io.log_dir` / a constraint is a no-op); a `derived` name never used (R3); an empty sweep dim (R4); a `derived` that is **constant** — derives from no sweep dim (R7); a `${name}` / `io.log_dir` `{name}` that resolves to no declared name (P) |
| Block shape | `workload` / `io` present but not a mapping (`io: []` / `io: "x"`) — a non-dict would be silently rebuilt as the default block |
| Symbol names | a `sweep` dim, `derived` name, `compound` group, or `compound` member name that is not a string **identifier** (it becomes an `${name}` / `_env` key); a `sweep` dict-sweep label or `compound` row label that is not a non-empty path-safe string (it reaches `io.log_dir` as a path segment) |
| Compound group | rows of a group declare different member sets; a group/member name collides with a sweep dim, derived name, another group, or another group's member |
| log_dir template | an `io.log_dir` `{field}` that is not a bare `{name}` — attribute (`{x.__class__}`), index (`{x[0]}`), conversion (`{x!r}`), format spec (`{x:04d}`), or a malformed template |
| Manifest | a `variants` manifest with an unknown top-level key, not exactly one axis, a non-identifier axis name, an empty axis, a non-path-safe label, a non-string / missing preset path, or an axis name that collides with an inner sweep/compound/derived name of a referenced preset |

### Concrete, post-expansion (`validate.validate_expanded`)

The **complete** schema judgment and the single gate that says "this config is
safe to hand to the Rust binary" — the *same* shared walk, with every placeholder
**resolved**, run on each expanded candidate **before `normalize`** (so
a coercion like `bool("false") == True` cannot hide an error). A candidate that
passes carries zero `${` anywhere, every provider tag resolved, every required
leaf present, every value the right type / an allowed choice.

| Class | Rejected when |
|---|---|
| Provider tag | a swept/derived `arch.type` / `worker.type` resolves to a tag not advertised for the contract — `type: ${k}` with `k="not_a_real_arch"` |
| Tag-specific required | with the tag concrete, one of *its* required params is absent — `worker.type` swept to `chunked_prefill` without `max_batch_tokens` |
| Type / choices | a swept/derived value is the wrong type or outside a closed set — `log_level: ${x}` with `x="verbose"`, a `"false"` string into a `bool` param |
| Unknown key | an unknown key in the concrete tree (re-run here so the gate is self-contained) |
| Placeholder residue | any `${...}` left in the tree after substitution — a whole-leaf one, or a partial `${...}` inside a larger string |

### Plan guards (cross-candidate, in `__main__`)

These compare runs across the whole expanded plan, so they live at the plan layer
rather than in either per-config judgment:

| Class | Rejected when |
|---|---|
| Distinct configs (R5) | two runs have identical config trees (differing only in `log_dir`) — a swept dim that changes no config value |
| Unique log_dirs | two runs would write to the same `log_dir` |
| Non-empty plan (R6) | expansion yields zero runs (empty dim, or constraints reject every combination) |

The raw and concrete judgments are duals over the same walk: raw catches what's
provable from the preset alone; concrete catches what only the fully-substituted
run reveals. An invariant test asserts the post-condition — any candidate the
concrete gate accepts has no placeholder residue.

**Not yet checked:** numeric range / sign (e.g. `replicas > 0`, `tp_size > 0`) —
this needs `min` / `max` on the Rust-owned ParamDef; not currently modeled.

## Cache prebuild (the contention fix)

A cache-miss run JIT-profiles a kernel and writes `profile.db`; N parallel runs
sharing a missing key would race the GPU (wrong timings) and the SQLite writer
(lock errors). So before any parallel launch, `cache_build.prebuild_caches`
handles every unique key **sequentially under the cross-launcher exclusive DB
lease** (INV-3). For each key it runs `dry-run`; only a non-zero missing count
runs `build-cache-only`, followed by a second `dry-run` that must report zero.
This is both the artifact contract for cache construction and the cross-process
singleflight check.

**Which params form the key is Rust-authoritative**: `cache_key` walks the tree
and collects every leaf whose ParamDef is tagged `affects_cache`. Runs differing
only in non-kernel params (request rate, replicas, `log_dir`, …) collapse to one
prebuild. `--cache-report` runs the binary's `dry-run` per key to show coverage
without building anything.

After the kernel caches, `prebuild_trace_caches` runs `simulator
build-trace-cache` once per distinct trace (trace files + input format + tags),
up to 4 at once, so a sweep's runs map the parsed trace
(`simulator/sim/frontend/cache.rs`) instead of each parsing it. A trace
already cached costs one mapping; a build that fails is only reported (each run
then parses the trace itself). `--rebuild-trace-cache` rewrites every trace's
cache; `VIBESIM_TRACE_CACHE=off` turns the cache and this step off. A `--remote`
job sets `VIBESIM_TRACE_CACHE_DIR` to `<workdir>/trace-cache`, shared by every
code version on that host, and `.trace_cache/` is never shipped.

### `energy:` — measure NVML energy, or refuse rows that lack it

```yaml
energy: false     # default; may be omitted
```
`--energy` / `--no-energy` override it for one invocation. A batch shares one
process and therefore one policy, so presets that disagree are rejected rather
than last-wins.

**Off by default because the window is expensive.** `Energy.perf` opens a second
loop per spec that runs for a fixed `DEFAULT_MIN_DURATION_MS` (500 ms) plus
warmup and a `nvmlInit()`. Measured on B200: 64 `rms_norm` specs profile
in 3.57 s with it off and 77.95 s with it on, and on a clean tp4/ep4 fill it was
the single largest cost — larger than the CUPTI timing it accompanies. Nothing
in the timing path needs it.

**On means rows must actually carry it.** `energy_j = 0.0` means "not measured"
on every path that can produce it (window skipped, NVML handle
unresolvable, column default), and the simulator writes the value straight into
its output parquet — where a cache filled without the window reads as a run that
drew no power. So `energy: true` also sets `VIBESIM_REQUIRE_ENERGY`, and
`profiling.facade` raises `UnmeasuredEnergyError` naming the kernel, backend and
count as soon as such a row is read. Re-profile those rows with energy on, or
run `energy: false` and read the zeros for what they are.

The policy is not a `RunConfig` field: the code that honours it is `Energy.perf`,
read from 96 runner call sites whose signatures carry only the kernel's own
arguments. So it is settled as process state (`set_energy_enabled`) and each
spawn carries it into the child by writing it into that child's input —
the simulator binary gets `VIBESIM_PROFILE_ENERGY` / `VIBESIM_REQUIRE_ENERGY` in
the environment `launcher.exec` builds for it, and a profiling worker gets an
`energy` key in the JSON payload, the same on the host path and the container
path. Exporting the two variables yourself still works as the outermost default;
an explicit flag or preset key overrides them without writing them back.

## Resume & output layout

- **Resume (default):** `.complete` is only a finalize commit, not proof by
  presence. Resume also parses `summary.json` and `raw/run_meta.json`, and checks
  the applicable request parquet schemas. Missing, truncated, or incompatible
  artifacts make the run pending again. `--refresh` re-runs everything.
  Aggregation still spans the whole sweep.
- **Metadata before spawn (INV-2):** so a crashed run still has triage info.
  Single run → `<log_dir>/` with `preset.json`, `git_snapshot/`, `manifest.json`,
  `raw/{params.json,command.txt,run_config.yaml}`, the buckets `raw/ plots/
  reports/ payloads/ traces/`, `stdout.log`, `.launcher/`, and the `.complete`
  marker. Sweep →
  an experiment root holding the shared `preset.json` / `git_snapshot/` and one
  subdir per run (run subdirs carry only run-specific files, no repeated copies).

## Sweep aggregation handoff

After a sweep, the launcher writes `sweep_manifest.json` at the experiment root
and invokes the analyzer-owned sweep collector. The manifest is also the durable
membership record consumed by later UI publication.
**Sweep axes are mechanism-agnostic**: any `sweep`/`derived` name that takes more
than one distinct value across runs (read from each run's stashed `_env`) is an
axis; constants are excluded. Axis order follows DSL declaration order.
Compound members are folded into their group axis. Each run is one row of an
axis-coordinate → output-folder map:

```python
sweep_manifest = {
    "schema_version": 1,
    "axes": ["<axis in DSL declaration order>", "..."],
    "runs": [{
        "path": "<run folder relative to experiment root>",
        "coordinates": {axis: value, ...},
        "labels": {dim: label, ...},
    }],
}
```

Membership is explicit: the analyzer never scans adjacent directories into a
sweep, and never merges different experiment roots. Aggregate analysis remains
best-effort; its failure does not fail completed simulation runs.
Repeated invocations under the same experiment root upsert manifest members only
when their ordered axis lists match. An axis mismatch is rejected instead of
silently mixing incompatible sweep geometries.

## CLI

```
python -m launcher <preset.yaml|json> [<preset2.yaml|json> ...]
                   [--override path=value ...]
                   [--dry-run] [--cache-report] [--kv-report | --kv-report-json]
                   [--weight-report | --weight-report-json]
                   [--refresh]
                   [--build-type <cargo-profile>] [--profile [--profile-freq HZ]]
                   [--energy | --no-energy]
                   [--no-analyze] [--no-plot] [--emit-backends [FILE]]
python -m launcher timing-predict <config.yaml|json> [<config2.yaml|json> ...]
                   [--build-type <cargo-profile>]
                   [--no-analyze | --analyzer-essential-only] [--no-plot] [--dry-run]
python -m launcher kernel-profile {list,query,count-missing,run,measure,merge-db,audit-provenance} ...
python -m launcher list-params [--human] [--build-type ...]
python -m launcher alignment sim <simulation.yaml|json> [simulation options]
python -m launcher alignment profile <profile.yaml|json> [--dry-run]
python -m launcher alignment timing-predict <timing_predict.yaml|json> [--build-type ...] [--dry-run]
python -m launcher alignment analyze <analyze.yaml|json> [--build-type ...]
python -m launcher alignment-campaign {check,render,run,label,extract,compare} ...
python -m launcher migrate-artifact-kinds (--check|--apply) [--registry PATH]
python -m launcher analyzer view <result-dir> [...] [--port N] [--host H] [--ui-dir DIR]
                   [--no-build] [--background] [--open] | analyzer view --stop [--port N] | --list
```

`analyzer view` opens finished results in the ServingStudio UI without the
Agent stack; see `analyzer/README.md`, "Viewing results without the full stack".

Global options may be added anywhere to any of these commands (`launcher/cli.py`
takes them off before dispatch): `--no-gpu`, and `--remote NAME` with repeatable
`--remote-set key=value` (see Remote execution).

- Simulation presets, timing-predict configs, and all alignment stage inputs
  accept YAML (`.yaml` / `.yml`) or JSON.
- Multiple presets run as one batch; single vs. sweep is decided by how many
  configs the preset(s) expand to.
- `--override path=value` patches the **nested** tree by dotted path
  (`io.log_dir`, `pools.main.groups.0.arch.tp_size`); the value is parsed as JSON
  when possible, else kept as a bare string.
  For example, a sweep that reads only request metrics can drop the per-iteration
  cost log with `--override io.cost_log_mode=off`, or keep 1 in 16 iterations with
  `--override io.cost_log_mode=stride --override io.cost_log_stride_iterations=16`
  (the same keys work under a preset's `io:`; see `simulator/log/README.md`).
- `--dry-run` validates + expands + prints the resolved configs; spawns nothing.
- `--cache-report` reports profile.db coverage per unique cache key, then exits.
- `--kv-report` prints each KV pool's layout, what one request at `max_model_len`
  holds per part, and the max concurrency under both `kv_overhead` modes, then
  exits (`kv_report.py`). It runs the binary's `kv-cache` subcommand, which
  builds structure only: no profile.db, GPU or log_dir. Candidates differing only
  in `workload`/`io` run once, and identical reports print once under every
  run's log_dir. `--kv-report-json` prints one document,
  `{schema_version, reports: [{log_dirs, kv_cache}]}`, where `kv_cache` is the
  run's `raw/kv_cache.json`.
- `--weight-report` prints each pool group's weights, from the compiled model
  (`simulator/contract/weight_layout.rs`, each model's `weight_layout()`), then exits
  (`weight_report.py`). It runs the binary's `weights` subcommand: structure
  only, no profile.db, GPU or log_dir. Only the deployment and each group's
  `gpu`, `replicas` and `arch` split a report. `--weight-report-json` prints
  `{schema_version, reports: [{log_dirs, weights}]}` to stdout (redirect it to
  a file), where `weights` is `{schema_version, pools: [{pool_tag, group, gpu,
  replicas, arch, weights, reason?}]}`. `weights` is `null`, with a `reason`, for
  a model that declares no layout. Otherwise it holds `gpus_per_replica`,
  `stages` and `models` (the target, then a draft if any). Each model has:
  - `summary`: params, bytes at the served precision, active params per token
    with and without the embedding table, per-GPU bytes per pipeline stage, and
    the majority layer kind;
  - `by_role`: the same per component role (attention, indexer, routed_experts,
    shared_experts, router, dense_mlp, norms, residual_mix, embedding,
    lm_head, other);
  - `layers[]`: `index`, `kind` (e.g. `kda+moe`), `attention` (type, Q/KV heads,
    head dims, MLA ranks, window, sparse top-k, indexer, KV dtype), params,
    bytes, active params, `differs_from_majority`, and `components[]` with
    tensors (shape, format, bytes), placement, per-GPU bytes and, for an expert
    bank, `experts {count, top_k, per_gpu, bytes_per_expert_per_gpu}`;
  - `outside`: embedding, final norm and LM head;
  - `shares_target`: for a draft, the target tables it reads;
  - `decode_reads`: the inputs of per-step weight reads on one GPU,
    `reads(B) = dense_bytes_per_gpu + B·lookup_row_bytes + Σ_banks
    layers·experts_per_gpu·bytes_per_expert_per_gpu·(1-(1-top_k/experts)^B)`.
- `--emit-backends [FILE]` enumerates the distinct kernels (structural, no GPU) and
  writes the annotated `backends:` skeleton (stdout, or `FILE`), then exits — the
  starting point for a `backends_file` (see the `backends` section above).
- `--profile` wraps a single run with `perf record` (skill `operate-profile-sim-speed`).
- `--no-gpu` (any mode, or `SERVINGSTUDIO_NO_GPU=1`) guarantees the command uses
  no GPU. The launcher sets the variable and empties `CUDA_VISIBLE_DEVICES` for
  itself and every child. Each GPU entry point in `profiling/` and
  `alignment/runner.py` checks it (`profiling/gpu_policy.py`), so a step that
  needs a GPU fails and names itself: a cache prebuild with missing rows
  (before any builder starts), a timing-predict cache fill, `kernel-profile
  run`/`measure`, and an `alignment profile` capture (`--resume` still works).
  A run over a warm `profile.db` is unaffected.
- `timing-predict` evaluates explicit batch shapes without a workload, scheduler,
  clock, or discrete-event simulation; its config is not a deployment preset.
  The launcher snapshots a private `raw/params.json` model/GPU projection so the
  necessary-work labeler can run; Analyzer does not expose that projection as
  prediction topology. Rust separately publishes
  `raw/prediction_provenance.json` from the concrete L4 model, and the launcher
  uses its authoritative `gpus_per_replica()` value in `prediction.meta.json`;
  timing-predict does not create simulation `run_meta.json`.
- `timing-predict --dry-run` builds the model on the simulator's dry-run bridge,
  checks every case against it, and prints the `profile.db` specs a real run
  would measure. It costs nothing, writes nothing under `log_dir`, announces no job,
  and needs no GPU. `alignment timing-predict --dry-run` builds the measured
  cases in a scratch directory and runs the same check. A real run also checks
  every case before costing the first, so a bad case writes no rows.
- Every first-class output root gets `artifact.meta.json` with one explicit kind:
  `simulation_run`, `simulation_sweep`, `timing_prediction`, `alignment_bundle`,
  `kernel_profile`, or `kernel_measurement`. Analyzer uses this marker as its only
  artifact-type discriminator; it never decides simulation vs. timing prediction
  from `raw/run_meta.json` or another incidental file.
- `migrate-artifact-kinds` is the one-shot legacy conversion surface. `--apply`
  scans registry roots plus managed-workspace descriptors, rejects the whole batch
  on any ambiguous/mismatched artifact, then atomically publishes missing markers.
  `--check` must report `missing_markers=0` before strict discovery is deployed.
- `kernel-profile` is the operator-facing L1 profiling entry. It dispatches to
  `profiling.cli`, which remains the owner of registry, DB, GPU execution, and
  artifact semantics. `python -m profiling ...` is a compatible developer entry.
- `kernel-profile run --output-dir DIR` snapshots the exact request, results,
  and ordered-axis curve payload under `DIR`; reopening that job reads its own
  result snapshot rather than a later mutable `profile.db` state.
- `list-params` dumps the Rust-authoritative schema (`--human` for a table).

### `export`: what one iteration launches

`export` lists the kernels one iteration of a preset's model launches, with their inputs and the tensors they read and write. It answers "what does
an engine have to run for this batch". It builds the structure only: no `profile.db`, no GPU, no times. A kernel therefore shows every candidate
backend, not the fastest one.

```bash
uv run python -m launcher export presets/unified_smoke.yaml --call lm_head \
  --batch '{"groups":[{"prefill_chunk_pairs":[[0,512]],"decode_kv_lens":[900]}]}'
```

```text
== unified [forward]
-- outside the layers
  + lm_head
      single_gemm/torch|torch_linear {"m": 2}
      reads last_tokens[2×4096] bf16
      reads lm_head.weight[128256×4096] bf16
      writes lm_head.output[2×128256] bf16
```

The preset must expand to exactly one run. `--batch` is one `timing-predict` case, as JSON or as a JSON/YAML file, with one group per
attention-DP rank. A speculative model takes `decode_requests: [[kv_len, query_len], ...]`, the FFN side of `afd` takes `tokens_per_group`.

| Option | Effect |
|---|---|
| `--pool P` | which pool; needed when the deployment has several |
| `--call TEXT` | only the calls whose name contains the text |
| `--rank R` | the blueprint of one rank: `1`, or `1/0` for nested ranks, outermost first |
| `--memory` | instead of the calls: the storages the batch uses, when each is first written and last used, and the workspaces the kernels need |
| `--layout` | a static address for every buffer instead of the list of calls |
| `--layers 3` / `3-5` | with `--layout`: only these layers |
| `--size NAME=BYTES` | with `--layout`: the size of a buffer the program does not know, such as a request-state cache; repeatable |
| `--moe-tile N` | with `--layout`: tokens per tile of FlashInfer's fused MoE, whose workspace is unknown without it |
| `--override k=v` | as for a run |
| `--json` | everything as one JSON document |

**Reading the list.** Identical layers are printed once (`-- layer 1-31 (×31)`). `+` marks a call this batch launches and `-` one it does not, with the
reason. A kernel line is `kind/candidate backends`, `×n` when it runs more than once, and the input. The list also names the preset's `backends` entries
that no slot uses.

**Approximations.** A call can carry a mark that says where the list stops being a recipe:

- its price is borrowed from a similar kernel, so the kernel shown is not the one an engine runs;
- part of the operation is not recorded, so do not write an engine from it alone;
- the op does not say which kernels it launches inside.

**One rank.** `--rank` prints that rank's own program as one graph: each read says which call wrote it (`← #351 L31.mlp_block.down_proj`), or that
it is a parameter, an input, or comes from another rank. It ends with the number of gaps and a list of them. A gap is something the recording does not
say, for example a tensor no call of this batch wrote. The exporter reports it and never guesses.

**Static addresses.** `--layout` needs `--rank` when the program has several ranks. It places buffers in three regions, 256-byte aligned: `held` (parameters,
request state, workspaces whose content is kept), `fixed` (workspaces with a fixed address), and `pool` (activations and one-launch workspaces). Two pool
buffers that are alive at the same time never share bytes. It prints the pool's size beside its lower bound, and lists every buffer it could not
place with the reason, usually a workspace whose size is not declared. For `presets/unified_smoke.yaml` with `--rank 0 --layout --layers 1`, the pool is
48,328,704 bytes, equal to its lower bound, and 10 workspaces are unplaced.

`profiling/program_exec` runs a program on a GPU at these addresses. `python -m alignment.kernel_order` compares the list with an engine
capture (`alignment/README.md`). Code: `launcher/kernel_listing.py`, `launcher/memory_layout.py`.

### Remote execution

`--remote NAME` runs a simulation, `timing-predict`, `kernel-profile
run|measure|fill` or a campaign's capture on another machine — to use its CPUs,
disk or GPUs — and blocks until the results are back here. The command is
otherwise the one you would run locally. A simulation or prediction runs with
`--no-gpu --no-plot`, so it never profiles and never draws PNGs; GPU work runs
in its env's profiler image (below).

```
python -m launcher presets/x.yaml --remote bigbox
python -m launcher timing-predict presets/predict_x.json --remote cluster \
    --remote-set launch.slurm.time=00:30:00
python -m launcher kernel-profile run single_gemm --backend torch_linear \
    --spec '{"m":8,"n":4096,"k":4096,"dtype":"bf16"}' \
    --output-dir logs/20261011_1_gemm_h200 --remote gpubox
```

**Configuration.** Remotes live in an untracked `remote.yaml`: `$VIBESIM_REMOTE_CONFIG`,
else this checkout's root, else the main checkout's root (so worktrees share one).
`remote.example.yaml` documents every field; the axes are independent:

| Field | Values |
| --- | --- |
| `access` | `local`, or `{ssh: host, port, identity_file, options}` (a server or a login node) |
| `launch` | `direct` (detached on the access host), or `{slurm: {time, partition, cpus_per_task, mem, account, extra}}` |
| `files` | `rsync` over the access host, or `shared` (the workdir is visible here at the same path) |
| `workdir`, `node_local`, `env`, `keep_versions`, `profile_runtime`, `ephemeral` | see the example |

ssh runs with `BatchMode=yes` (an agent turn has no terminal and no ssh-agent,
so use a key file without a passphrase) and one shared ControlMaster connection
under `$TMPDIR`. When `.remote/known_hosts` exists beside remote.yaml it is the
only host-key store, so a sandbox that cannot write `~/.ssh` still connects;
seed it once with `ssh-keyscan host >> .remote/known_hosts`. The remote needs
`bash`, `rsync` and `flock` on its login-shell PATH, plus `uv` and `cargo` for a
simulation or prediction, or docker for GPU work (below); Slurm needs the
workdir on a filesystem its compute nodes share.

**What happens** (`remote/run.py`):

1. The command is planned here (built and expanded, as a dry run would), which
   fixes the experiment root. It must be a relative directory under `logs/`, and
   `--remote` must run from the checkout root, so the same relative path means
   the same place on both sides. `--dry-run`, `--cache-report`,
   `--emit-backends` and `--profile` stay local.
2. Under a managed Agent job the job is registered here, and the identity file
   that produced (`experiment.meta.json`, or a seed `prediction.meta.json`) is
   copied into the remote output directory, where the remote run keeps it. The
   remote job runs without the managed context and never registers.
3. The code is shipped as a file tree with `.source-stamp.json` (commit, status,
   capped diff, profiler stamp), not as a repository: tracked and untracked
   non-ignored files, the req-frontend submodule, the ignored `Cargo.lock`, and
   ignored data under `trace/`. Inputs under `logs/` named on the command line
   (a preset, a predictor config or its cases file) are copied to the remote's
   `logs/`; any other ignored input is an error.
4. The remote builds once per set of build inputs and runs the job with its own
   private profile.db copy on node-local disk (`remote/node.py`).
5. Output is relayed every ~10 s, with a heartbeat at least once a minute.
   Ctrl-C or SIGTERM stops the remote job (`kill` or `scancel`). A remote that
   cannot be reached for 10 minutes ends the wait with an error that names the
   job's remote directory; the job itself may still be running there.
6. The output directory is copied back without `raw/cost_log/` and `plots/`
   (everything, if the remote is `ephemeral`), and `remote-run.json` beside it
   records the remote, host, remote path, code version, job and Slurm ids,
   times and exit code. A copy that fails is recorded there as `incomplete` and
   fails the run. Whatever stops a run early, no managed job is left `running`:
   it is reported `failed`, or `interrupted` on Ctrl-C.

Rerunning the same command resumes on the remote exactly as it would locally:
the remote `logs/` is one tree across code versions.

**Remote layout** (`remote/layout.py`). Only code is kept per version, hard-linked
to the previous version so an unchanged file costs nothing; the heavy parts exist
once per remote:

```
<workdir>/src/<version>/   shipped tree (+ .venv, bin, logs symlinks)
<workdir>/venvs/<key>/     one per uv.lock + groups (CPU groups only: launcher, analyze, dev)
<workdir>/build/src/       the one checkout cargo builds in (a fixed path keeps it incremental)
<workdir>/build/target/    the one cargo target
<workdir>/bin/<hash>/      binaries per set of build inputs
<workdir>/logs/            every experiment, kept
<workdir>/jobs/<id>/       job.json, stdout.log, exit_code, job.sbatch
```

A version whose Rust sources did not change reuses its predecessor's binaries;
a Rust edit recompiles only this repository's crates. Builds are serialized by
a lock on the access host. A failed analyzer build is not collected (the run
skips post-run analysis), so a stale `analyze` never passes for the new one.
`keep_versions` (default 10) prunes the least recently used `src/` trees other
than the caller's and those of unfinished jobs, binaries no tree links to (under
the build lock), and sends abandoned for a day; the shared `build/target` grows
like any cargo target and can be cleaned with `cargo clean`. A checkout that
changes while it is shipped fails the send rather than misname the copy.

**Prebuilt binaries.** A job runs with `VIBESIM_BIN_DIR` set, which makes the
launcher use that directory's `simulator`, `analyze` and `deployment_schema.json`
instead of running cargo (`binaries.py`). The set records its build inputs
(from cargo's dep-info, so `include_str!` data counts) and their hash; the
launcher recomputes the hash against its own checkout and refuses a set built
from other sources or another Python, and checks the schema against the
simulator's own `list-params`. Only `--build-type release` can use it.

**GPU work** (`kernel-profile run|measure|fill` and `alignment-campaign run
--phase <profile pass>`). A GPU job always runs on the interpreters of its env's
profiler image (`profiling/container/images.py`) over the shipped tree — never
on a host venv, and an env with no image is refused. Nothing GPU-side is built
or installed on the remote: no venv, no torch, no cargo. With `profile_runtime:
docker` (the default) each GPU job is one container of that image
(`remote/launch.py` `container_script`), a temporary in-image pod: the shipped
tree, job directory, node-local scratch and every `mounts` entry are
bind-mounted at the same absolute path, and `node.py` runs on the image's
interpreter. So a remote used only for GPU work needs ssh, rsync, and docker
with GPU support (the user in the docker group, a driver that runs the image's
CUDA).

The image is named by a hash of its dependency inputs; when the remote lacks
it, it is sent from here, so build it here first. Only the layers the remote
lacks move (`remote/image_send.py`): the image is pushed to a `registry`
container on this machine's loopback, over a persistent store
(`~/.cache/vibesim-profiler/registry`, or `VIBESIM_PROFILE_REGISTRY_DIR`), and
the remote pulls it through an `ssh -R` forward, then the image id is checked
against this one. A new tag of an image the remote already has costs its last
few layers (seconds); the first send of an image pays for compressing all of it
into the store, and a remote whose layers came from `docker load` pulls them
once more, since docker cannot match them to registry digests. `python -m
launcher.remote.image_send clear` empties the store.

The container's GPUs are named by UUID, in the device request and in
`CUDA_VISIBLE_DEVICES` (as `profiling/exec/local.py` does: under Slurm's device
cgroup an index means another card to dockerd, and rootless Podman ignores the
request). Under Slurm the job asks for the GPUs it needs (`--gres=gpu:N`, or
more with `launch.slurm.gpus`) and takes those it was allocated; a direct
remote lists its `gpus`, or says `gpus: auto` to take idle ones (no compute
process, little memory used) when the job starts. Where other users run GPU
work outside the scheduler, `gpu_wait: {min_free_mib, quiet_s, timeout_s}`
holds the container until its GPUs have that much free memory, logging who
holds them, and gives up with exit 75. `/cache` (JIT, compile and tactic
caches, `HOME`) is `<workdir>/cache/<key>`, keyed per image base and GPU
architecture as `image_cache_key` keys it locally.

- `kernel-profile run|measure --remote NAME`: the controller and its workers
  run in one container (`VIBESIM_PROFILE_RUNTIME=in-image`). `--output-dir` is
  required and must be under `logs/`; `--db` is refused. The job measures into
  its own copy of the profile DB directory, which is fetched and merged into
  this checkout's (`VIBESIM_PROFILE_DB` or `profiling/profile_db/`) under the
  profile-DB write
  lease. A conflicting row merges nothing: the report is left in the output
  directory. `--fresh` writes no rows and merges nothing. The whole output
  directory comes back; `remote-run.json` adds the image and its id, and the
  artifact metadata carries the observed GPU as for a local run. Under a
  managed job the `kp_`/`km_` id is registered here and seeded into the remote
  output directory, as for a prediction.
- `kernel-profile fill --work WORK.json --output-dir logs/... --remote NAME`:
  measure the work list `python -m launcher PRESET --export-missing WORK.json`
  wrote (the specs a cache build would measure, found without a GPU), split
  per profiler image, one job each; the rows merge into this profile.db.
- `alignment-campaign run --phase <profile pass> [--phase <another>] --remote NAME`: the cases are
  rendered here, with a host profile that names the remote's model and corpus
  paths and device role `"0"` (the container sees only its GPUs,
  `presets/alignment/hosts/example.yaml`). The ready cases are sent, and one
  job captures them, sharing servers, and finishes them on the image's capture interpreter, with the
  image's own engine and nsys whatever the profile names. With no host-side
  runner around it, the capture owns its autotune policy
  (`alignment/image_runtime.py` `capture_unhosted`): without
  `--allow-autotune` it needs a warm-caches manifest in `/cache`, and when there
  is none for the deployment a warm-up pass runs first in the same job (under
  `<phase>.warm-caches`), so the capture itself never tunes. Each case's phase
  directory comes back whole, `.nsys-rep` included, and profile results record
  paths relative to their directory, so a copy reads here. Every other
  campaign verb and phase runs here.

**A remote that is a profiler image** (`profile_runtime: in-image`, e.g. a
RunPod pod started from one). There is no docker inside, so the GPU jobs above
run on the pod's own interpreters, and only for the envs that image serves.
Before anything runs, the remote's `/etc/vibesim-profiler-image.json` (written
by every profiler Dockerfile) must name the inputs of the image this checkout
assigns the env; nothing is built, synced or sent. Such a remote runs GPU work
only. Workers never use an image's entrypoint (an engine image has none,
others' is the worker), so start the pod with entrypoint `bash -c` and this
command, which installs ssh and rsync, keeps the image's environment for ssh
sessions, and authorizes the pod's `PUBLIC_KEY`:

```
export -p | grep -vE '^declare -x (HOME|PWD|OLDPWD|SHLVL)=' > /etc/profile.d/00-vibesim-image.sh
apt-get update -qq && apt-get install -y -qq openssh-server rsync >/dev/null
mkdir -p /run/sshd /root/.ssh && echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && exec /usr/sbin/sshd -D -e
```

Expose `22/tcp` (RunPod's proxied ssh cannot carry rsync), pull the image from
a registry under the same tag (`docker tag` + `docker push` from here), and
set `ephemeral: true` so results come back whole.

**Limits.** One invocation is one blocking remote job; a managed job's
capability token must outlive it (6 h). A job whose process or allocation
vanishes without an exit code fails after three consecutive polls.

### Staged simulation ↔ real profiling alignment

`launcher alignment` is the only launch surface for a cost-model alignment run.
It exposes four explicit stages with four independent configs:

- `alignment sim` passes the simulation config through the ordinary
  build → validate → expand → cache → run pipeline.
- `alignment profile` uses the profiling config to launch the instrumented vLLM
  server, NSYS capture, and the req-frontend load generator, ending at
  normalized `parsed.json`.
- `alignment timing-predict` pairs those completed artifacts, generates exact
  predictor cases, and runs the offline predictor. Its arch, GPU, and complete
  per-role backend policy come from the simulation preset, normalized exactly as
  `launcher sim` normalizes it: `backends_file` folded in and schema defaults
  filled. No completed simulation is needed, and the preset must expand to one run.
- `alignment analyze` assembles the analyzer manifest from completed artifact
  directories and invokes only the enabled top-level alignment subjects.

Keep `simulation.yaml`, `profile.yaml`, `timing_predict.yaml`, and `analyze.yaml`
under one dated experiment directory. The simulation file is a normal preset.
The other three schemas are parsed strictly by `launcher/alignment_config.py`;
their relative paths are anchored to the declaring file.

There is intentionally no automatic sequential mode. After `profile`, the user
inspects `parsed.json` before writing the tagged `input_builder` policy in
`timing_predict.yaml`. That phase writes cases, case map, generated generic
predict config, predictor output, and `timing_predict_input_manifest.json` only
under its own root. It does not know the analyze config or embedded kernel labels.
`alignment analyze` later validates and snapshots the labeled folded inventory and writes
`alignment_manifest.json`, reports, payloads, plots, and analyzer logs beneath
the analysis root.
The simulation's `workload.trace_files` should contain exactly the profiling
config's `workload.frontend.path`. The check happens when `timing-predict` pairs
the artifacts; a mismatch prints `[warn] alignment trace mismatch` but is
non-fatal. The profiling workload selects a typed req-frontend
frontend (`frontend.type: session` or `independent`) and supplies the current
synthetic-text inputs directly as `text_file` and `tokenizer`. A request-builder
tag should be introduced only when another construction path has real runtime
dispatch; unrelated trace schemas are not normalized into one sparse row.

Alignment requires a direct `deployment: unified` result with one main group,
one replica, and matching profile/simulation tensor-parallel sizes. A TP profile
uses exactly `server.tp_size` visible CUDA devices and a simulation
`llama3_dense_tp` arch with the same `tp_size`. The first input-builder variant is
`{type: vllm_text, measured_phase: forward, group_assignment: single}`. The
labeled folded inventory belongs only to `analyze.yaml`; iteration and E2E
analysis can be enabled independently.

Example:

```yaml
# timing_predict.yaml
schema_version: 1
simulation_log_dir: ./simulation
profile_log_dir: ./profile
log_dir: ./timing_predict
input_builder:
  type: vllm_text
  measured_phase: forward
  group_assignment: single
```

```bash
uv run python -m launcher alignment sim logs/<experiment>/simulation.yaml
uv run python -m launcher alignment profile logs/<experiment>/profile.yaml
uv run python -m launcher alignment timing-predict logs/<experiment>/timing_predict.yaml
uv run python -m launcher alignment analyze logs/<experiment>/analyze.yaml
```

### Alignment campaigns

`alignment-campaign` sits above those stages and drives a whole matrix of cases
from a declarative pack in `presets/alignment/<pack>/` — rendering every phase
config, running one phase across all ready cases, labeling to a fixpoint,
extracting metrics by a fixed formula table, and judging them against declared
tolerances and a recorded golden.

It adds no stage and no evidence: it invokes the four commands above unchanged.
The batch axis is deliberately **one phase across N cases**, so `run` requires
`--phase` and offers no `--all` — the inspection point between phases stays.
Several profile passes may be named at once; they then share servers.

See `launcher/alignment_campaign/README.md` for the pack schema and the verbs.

See skill `operate-run-simulation` for preset/sweep authoring conventions and dated log
dirs.
