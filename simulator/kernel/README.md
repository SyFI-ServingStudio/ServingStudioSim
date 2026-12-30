# L1 Kernel — the Rust cost layer

This is where the simulator answers **"how long did this work take?"** It owns
no event loop and no model semantics; it turns *kernel shapes* into *metrics*
(time / flops / bytes / energy) and composes those leaf metrics into a per-iter
total. It never measures a GPU itself — it asks the Python profiling layer for
profiled samples, fits an interpolating cache over them once, then evaluates that
cache millions of times.

This is the practical, code-matching reference. For the layer overview see
`doc/detailed_design/L1.md`, and `COST_TREE.md` for the CostTree spec. If this file
disagrees with the code, the code wins — open an issue.

## What it exposes / what it requires

**Exposed upward** (re-exported from the `kernel` crate, see `lib.rs`) — higher
layers (L2 ops and the L4 compile, `simulator/language/compile/mod.rs`) consume these:

- **Kernel surface:** the `KernelConfig` trait and the `Probe` / `CacheProbe`
  traits (`eval(&Input) -> LeafMetrics`, the per-leaf cost query). Note
  `Kernel<S>` and the per-kind `*KernelConfig` / `*KernelInput` are **not**
  re-exported here — import them from `kernel::kernels::*`.
- **The cost tree:** `CostTree`, `CostNode`, `CostTreeBuilder`, `Evaluator`,
  `FlatCostNode`, `CostManifest`, `LeafDesc` — build a cost structure once, then
  stream per-iter metrics through it.
- **Metric / coverage types:** `LeafMetrics`, `Metrics4`, `CoverageFlags`.
- **cost_log capture:** `SlotInput`, `AttnPrefillLog`.
- **Sweep grid:** `SweepGrid`, `Axis`, `Coords`, the `SweepCoords` trait + derive.
- **Cache introspection:** `kernel-query eval` accepts physical Input JSON;
  `eval_coords` evaluates declared cache coordinates directly for Analyzer grid
  views, including ragged and re-axis kernels.
- **The bridge:** `PerfApiBridge`, `BuildError`, `KernelMissing`.
- **Derives:** `KernelConfig`, `SweepCoords` (re-exported under the trait names).

**Required from below:** the Python **`profiling.perf_api`** facade (the L1
profiling package), reached over PyO3 by `bridge`. The bridge calls
`get_{kind}_times` / `count_missing_{kind}` / `enable|disable_jit_profiling` /
`get_current_gpu_name`. The host must therefore have the PyO3 env wired (the
launcher does this) and a populated `profile.db`.

## The two phases (the central idea)

The structure of a cost query is stable across iterations; only the leaf numbers
change with batch shape. So the work splits cleanly:

```
BUILD (once per run)
  KernelSpec::sweep_grid  ─→  enumerate(config, grid, backend) ─→ Vec<ArgsPayload>
        │                                                              │
        │                                  PerfApiBridge.get_times ────┘  (PyO3 → profile.db)
        ▼                                          │
  Kernel<S>::build  ◄── fits a Cache over the profiled samples per backend
  CostTreeBuilder   ─→  CostTree (recursive CostNode tree + ordered leaf slots)
                              │  flatten()
                              ▼
                         Vec<FlatCostNode>  + CostManifest sidecar

EVAL (every iteration, hot path)
  for each leaf:  Kernel::eval(&Input) ─→ LeafMetrics   (cache interpolation, best-of-N backend)
        │  Evaluator streams them into buf[slot] in visit order
        ▼
  CostTree::aggregate(flat, buf, scratch) ─→ one LeafMetrics   (single reverse pass, reused scratch)
```

**Build** profiles the sweep grid and fits a cache; **eval** is pure
interpolation + a bottom-up fold. Names exist only at build time (in the slot
list / manifest), never on the hot path or in log rows (INV-5).

## Directory map

```
lib.rs            Public re-exports of the `kernel` crate (the upward surface above).

bridge/           The PyO3 boundary to Python profiling.perf_api.
  core.rs           PerfApiBridge: get_times / count_missing / JIT toggle /
                    get_current_gpu_name + dry-run report accumulation.
  payload.rs        Wire types: KernelKind (=&'static str), ArgsPayload, DType,
                    KernelMetrics (raw profiled row → flops()/bytes() derivations).
  error.rs          BuildError / PerfApiError.

kernels/          One file per kernel kind + the generic engine.
  engine.rs         KernelSpec + KernelConfig traits, Kernel<S> (build/eval/Probe),
                    and the `register_kernel!` inventory hook (no central enum).
  single_gemm.rs    Example kind: declares Config/Input, KIND, sweep_grid,
  rms_norm.rs       cache_kind, enumerate. All the generic machinery is in engine.
                    Some kinds, by family:
                    gemm       single_gemm · batched_gemm · grouped_gemm ·
                               fp8_blockscale_grouped_gemm
                    quantize   fp8_block_quant · fp8_per_token_group_quant
                    norm       rms_norm · residual_rms_norm ·
                               all_reduce_residual_rms_norm · elementwise
                    attention  flashinfer_attn_{prefill,rect,decode} ·
                               kv_cache_append · mla_cache_append · vllm_mla_rope
                    DSA        dsa_index_cache_append · dsa_mqa_logits_prefill ·
                               dsa_paged_mqa_logits_decode · dsa_topk_prefill ·
                               dsa_persistent_topk_decode · dsa_sparse_mla_attention
                    MoE        moe_alltoall · moe_alltoall_prepare ·
                               moe_finalize_routing
                    comm       all_reduce · p2p_intra · p2p_inter

cache/            Fit profiled samples → an interpolating cache; eval off-grid.
  mod.rs            Cache trait, CacheKind enum, build_cache dispatch, OutlierWarning.
  interp.rs         Metrics4 (f32, SIMD-packed), LeafMetrics, CoverageFlags, the
                    branchless `locate` (the measured hot-path floor).
  linear_1d.rs · linear_2d.rs · linear_3d.rs
  backend.rs        BackendCache: one backend's cache, its reach, and off-grid pricing.

sweep.rs          SweepGrid + Axis presets (e.g. token_axis, a profiler↔sim
                  contract curve) + Coords / SweepCoords (Input → coord projection).
cost_tree.rs      CostNode/FlatCostNode/CostTree/CostManifest + Evaluator +
                  aggregate(). The compile-once-eval-many structure.
slot_input.rs     SlotInput: closed enum of leaf inputs, captured for cost_log.
result.rs         Probe (typed per-leaf eval) + CacheProbe (dyn, JSON, for
                  the kernel-query introspection subcommand).
routing.rs        RoutingDistribution: MoE expert ppm + Hamilton apportionment.
```

## Adding a kernel

One file: `kernels/<kind>.rs` declaring `Config` (`#[derive(KernelConfig)]`, must
carry `backends` + `gpu_name`), `Input` (`#[derive(SweepCoords)]`), a unit
`Spec: KernelSpec` with `const KIND`, and `sweep_grid` / `cache_kind` /
`enumerate`; end with `register_kernel!(FooKernel, FooSpec)`. The generic
`Kernel<S>` supplies build/eval/`Probe`, and `inventory` wires it into the
`kernel-query` dispatch with no central match. Add the kind to `kernels/mod.rs`
and, if its input reaches a leaf, one line in `slot_input.rs`. Full end-to-end
procedure: skill `top-add-kernel`; the Rust kernel/cache wiring alone is skill
`impl-wire-kernel-to-rust`, and its cache-fidelity check is `impl-validate-kernel-cache`.

Every spec also declares `const PAST_GRID`, with no default: how it prices an
input past the profiled grid, and what that rests on.

- **`PastGrid::Trend(basis)`** — one rule for every cache
  (`BackendCache::eval_past_grid`). Above the grid a launch is a start and work:
  the start comes from the axis's first point, the speed of the work from its last
  point alone, and n times the size is n times the work. It is never less than the
  edge. Several axes past their last points add or multiply their work as the
  `Extrapolation` of a 2D or 3D `CacheKind` says. Below it
  the time keeps the slope from the first point to twice it, is never more than the
  edge, never less than proportional to the size, and never zero. `basis` says how
  far to trust it, and a test holds it to the tables in `profile.db`: each table,
  without its points in the outermost factor of 4, predicts its own outermost
  points. `Basis::HeldOut`: nine of ten predictions on every axis side are within
  1.5x. `Basis::Rough`: some side is worse. `Basis::Untested`: no table has enough
  points to try. The errors are in `tests/golden/arch/past_grid.json`; the test is
  `just test-arch-golden past_grid`. Write `Basis::Untested` for a new kernel, record
  its goldens, run `tests/golden/arch/past_grid_configs.py`, and the test says what to put.
- **`PastGrid::UpperBand(basis)`** fits a least-squares slope for each metric
  when building a one-dimensional backend cache. It uses measured points from
  one quarter of the largest measured coordinate through that coordinate.
  Above the grid, the line starts at the last measurement and follows the fitted
  slope. Each metric is bounded below by zero. Fewer than three usable samples,
  no spread in the coordinates, or a nonpositive or nonfinite time slope select
  `Trend` instead. Below the grid and on multidimensional grids, `Trend` still
  applies. The same holdout test refits the slope using only the retained points.
- **`PastGrid::ByInput(f)`** — the kernel's own rule, for a kernel whose code or
  measurements say more than the trend. `OffGrid::Bandwidth` holds the nearest grid
  point's achieved bandwidth: the input's logical bytes, counted as the backend's
  profiler counts them, over that point's own, for a kernel whose bandwidth measured
  flat across its largest shapes. An input nowhere below the grid never costs less
  than the edge, and one without bytes takes the trend. `OffGrid::Launches` splits
  an input the kernel runs as independent sequential launches and sums them.
  `OffGrid::Trend` is the trend. `kv_compress_store` (bandwidth) and
  `sparse_indexer_logits_prefill` (launches) are examples.

An axis can end where the work does: a query row reads at most its top-k and window,
so once every row reads that many, a longer context is the same launch. There
`cache_coords` stays at the axis's last point (`causal_rows::within_axis`), which is not
extrapolation.

A missing grid point is never a reason to reject a shape the production kernel runs.

### Limits

Every limit in `kernels/` is one of three kinds, and its message or comment says
which and names the source:

| Kind | Where it is written | What happens past it |
| --- | --- | --- |
| The real kernel does not support it (kernel source, or the runner that checks for it) | config: `validate_config`. One backend's shape bound: `backend_runs`. A shape no launch has: `infeasible_mask` | a config returns `BuildError::InvalidConfig`; a shape is never profiled |
| It was not measured | config: `validate_config`, worded "measured at". Shape: the last point of a `sweep_grid` axis | a config returns the same error; a shape is priced as `PAST_GRID` says |
| The measurement does not fit | `infeasible_mask`, against `sweep::MAX_PROFILE_ALLOCATION_BYTES` or a constant that says why it differs | the cell is not profiled and the cache answers from the cells around it |

A config check never panics. What still asserts in a kernel file is an invariant
of the file's own code or a run-time `Input` an op built wrongly.

Three optional `KernelSpec` hooks (default no-ops, but load-bearing when needed):

- **`profile_kind()`** — the profiler facade / `profile.db` table the specs are
  profiled against (`get_{profile_kind}_times`); defaults to `KIND`. Override when
  a cache *variant* (same physical kernel, different cache axes) reuses an existing
  kind's profiled rows: the variant keeps its own `KIND` for registry/identity but
  profiles through the base kind's facade.
- **`infeasible_mask()`** — row-major mask (aligned with the grid / `enumerate`)
  of physically unreachable cells; their sample is forced non-finite at build so
  the cache leaves it out instead of fabricating a value. A lookup whose cell lacks
  one corner of four reads the plane through the other three; one that lacks more
  averages what is left and is flagged `EXTRAPOLATED`. Prefer axes whose every pair
  is a shape that exists: `flashinfer_attn_prefill` sweeps `(prefix_len, append_len)`,
  while `dsa_mqa_logits_prefill` (`num_queries <= num_keys`) needs the mask.
- **`backend_runs()`** — whether one backend's code can run a grid cell (a
  shape bound the other backends lack, such as a 16-bit row count). A cell a
  backend cannot run is never profiled for it, and the hook is asked about an
  input's own launch as well: one the backend cannot run answers `NO_COVERAGE`,
  never an extrapolation. An input it can run past its last runnable cell is
  answered from a cache refitted over the box of cells it runs (low edge held,
  off-grid rule above), flagged `EXTRAPOLATED`, and best-of-N prefers any backend
  that reaches the input (`BackendCache::limit_reach`). Past the grid's own edge
  the backend answers as `PAST_GRID` says.

A slot whose answer still carries `NO_COVERAGE` (no backend measured or may
extrapolate to it) aborts the run or timing-predict, naming the slot, kind,
backends, GPU and input (`CostBuffers`): a missing measurement is never priced
as 0 ms.

Every lookup that leaves measured data (off the grid, on a masked cell, beyond
the cells its backend can run, or with no coverage) warns once per
`(kernel instance, axis, side)` / masked / reach / no-coverage key, naming the
backend, the requested coordinate against the grid range and what the cache
did (`kernel/lookup_warn.rs`). The run's end logs a
`[lookup-summary]` tally and writes `<log_dir>/raw/lookup_warnings.json`
(`run` and `timing-predict`); an empty `entries` list means every lookup stayed
on measured data. The hot path pays one compare per lookup.

## Cross-language identity (must stay equal)

```
KernelSpec::KIND  ==  Python table_name  ==  Python facade stem
   e.g.  "single_gemm"
→ bridge calls   format!("get_{kind}_times")  → "get_single_gemm_times"
→ Python exposes get_single_gemm_times (generated by profiling/facade.py)
```

A kernel's `ArgsPayload` field set (from `enumerate`) is the wire schema that the
Python `*Args` dataclass validates — the two must match field-for-field. The
sweep `Axis` presets are equally a contract: every grid point must be a profiled
row, or build fails with `MissingEntry` (a `build-cache-only` run fills them).

## Key types at a glance

- **`KernelMetrics`** (bridge) — a raw profiled row (f64 + optional rate fields).
  `flops()` / `bytes()` derive absolute work from the rate × time (comm rows use
  `busbw × time`; compute rows use `mem_bw × time`).
- **`Metrics4`** (cache) — the f32, 16-byte-SIMD-packed `{time,flops,bytes,energy}`
  stored/blended inside caches and rolled up by the aggregate.
- **`LeafMetrics`** = `Metrics4` + `CoverageFlags` — the per-leaf eval result.
  Coverage (`EXTRAPOLATED` / `JIT` / `NO_COVERAGE`) ORs up the tree, so an
  off-grid leaf anywhere surfaces at the root.

The compose/aggregate machinery (`CostNode`, `FlatCostNode`, `CostTree`,
`Evaluator`, `CostManifest`) has its own write-up — see **[COST_TREE.md](COST_TREE.md)**.

## Build-time vs runtime safety

`PerfApiBridge::new()` calls `disable_jit_profiling` so the default state is
"sim-runtime-safe": a cache miss raises `MissingEntry` rather than launching a GPU
profile mid-simulation. `build-cache-only` and `timing-predict` do not turn JIT on:
they walk the build in dry-run mode, measure every recorded miss in one batch,
then build on a strict bridge (`fill_missing_profiles` in `bridge/core.rs`). Only
the single-kernel `kernel-query` paths profile on demand.
`enable_dry_run()` switches build to count-missing-only (no cache fit), feeding
the launcher's `--cache-report`.

## Kernel-config records

profile.db rows carry the args of one grid cell, but not which config or which
cell asked for them, and `enumerate` only runs forward. `enable_config_records()`
makes `Kernel::build` record, in any bridge mode, each config it builds:
`KernelConfig::identity` (every field but `gpu_name` and `backends`, with `Dim`
values only), the GPU, the sweep grid with the args of each cell (without
`backend`, which must be the only column that differs between a config's
backends), the infeasible cells, and every `(pool, role)` that built it.
`cost-trees --kernel-configs` gives each arch block's under `kernel_configs`.
