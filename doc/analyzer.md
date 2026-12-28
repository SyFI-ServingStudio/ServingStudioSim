# Analyzer

Post-run analysis turns a run's parquet logs into **numbers** (for a human or LLM)
and **plots** (for the user), including paired measured-vs-simulated alignment
profiles. It is the design contract for the analyzer: follow it so new metrics stay
uniform instead of re-fragmenting into per-deployment analyzers.

The analyzer is a **standalone crate** (`analyzer/rust`, binary `analyze`) with
**no `simulator` dependency**, so it never drags in PyO3. It reads sim parquet
**by column name** behind a presence check that fails loud when the log schema
drifts. This document is the current-state contract; for the file-by-file,
code-matching reference — and the live per-subject catalog — see
[`analyzer/README.md`](../analyzer/README.md), and for the workflow of adding a
metric use the `add-analyzer-subject` skill.

## The split: Rust computes, Python renders

The analyzer is two programs joined by one JSON contract, which is the **only**
boundary between the halves:

- **Rust does all compute.** It scans the run's parquet with DataFusion (parallel
  vectorized scan, predicate/projection pushdown, parallel hash-aggregation), does
  the math, and writes `reports/<subject>_report.json` (numbers) plus
  `payloads/<subject>_<shape>.json` (arrays).
- **Python only renders.** It draws matplotlib over the payload JSON and **never
  opens a parquet file**, so a run can be re-rendered without recomputing and an
  LLM can read a report with no plotting stack installed.

Neither half depends on the other's world: the Rust side never links `simulator`,
the Python side never touches parquet.

## The report/payload contract

Both halves agree on the per-run layout — `raw/` (sim parquet + sidecars) ·
`reports/` (numbers JSON) · `payloads/` (plot JSON) · `plots/` (PNG) — and on a
two-shape JSON envelope, each stamped with `schema_version` (`io::SCHEMA_VERSION`;
bump on any breaking envelope change so the renderer can refuse a payload it does
not understand):

- **report** `<subject>_report.json` — `{schema_version, meta, available,
  metrics | totals | segments, definitions}`. A distribution subject uses
  `metrics: {<name>: {n, mean, p50, p90, p99, max}}` (`null` = no samples); a
  time-series subject uses `totals` plus a `segments` array.
- **payload** `<subject>_<shape>.json` — `{schema_version, meta, …arrays…,
  definitions}`, arrays only. An `available: false` / empty payload means "nothing
  to draw": the renderer prints the reason and skips rather than erroring.

Both shapes are built inline with `serde_json::json!` values. `definitions` — a
small map of one-line metric definitions — is embedded in both the report and the
payload so each artifact is self-describing.

A subject may publish named **variants** when the same schema represents explicit
counterfactual policies. The primary report/payload names remain the backward-
compatible default; each variant gets its own durable files and descriptor hrefs.
Variants are not separate subjects and inherit the subject's schema version.
Optimality publishes primary unlocked artifacts plus a `batch_locked` variant.

## The flat registry

`registry.rs` holds **one** `SUBJECTS` catalog and **one** `run_subject` dispatch
for every category. A **subject** is one analysis emitting one `(report, payload)`
pair; a **category** groups subjects that share an analytical grain and parquet
source. The category is a tag and a source folder (`src/<category>/`), **not** a
registration unit — the registry is deliberately flat, so adding a metric is one
`SUBJECTS` row + one `run_subject` arm + the subject's module, never a new
per-category dispatch. The live per-subject list lives in
[`analyzer/README.md`](../analyzer/README.md) (the Subjects catalog).

## Explicit artifact identity

Every first-class artifact root carries an immutable `artifact.meta.json`:

```json
{"schema_version": 1, "artifact_kind": "timing_prediction"}
```

The allowed kinds are `simulation_run`, `simulation_sweep`,
`timing_prediction`, `alignment_bundle`, `kernel_profile`, and
`kernel_measurement`. This marker is the sole Analyzer discovery type source;
runtime code does not infer a type from `raw/run_meta.json`, `raw/params.json`,
or a subject-specific metadata filename. Container kinds (`simulation_sweep`
and `alignment_bundle`) may contain other explicitly marked resources.

Launchers publish the marker before starting artifact work. Catalog inclusion
still requires that kind's own descriptor/manifest, so an in-flight directory
is not prematurely exposed. Historical roots are converted only by the
one-shot `python -m launcher migrate-artifact-kinds --apply`; its legacy-shape
inference is deliberately isolated from runtime discovery.

## Categories: grain plus source

A category is defined by its **analytical grain** (the unit of analysis) and its
**input source family** — the shared grain + source is exactly what lets its
subjects reuse the same extraction code and cohabit a folder, and it is the test
for "new subject in an existing category" vs. "new category". The current
categories:

| Category | Grain | Source |
|---|---|---|
| `request` | one request (session = rollup) | `request_slo` |
| `throughput` | system over a time segment | `request_state` snapshots |
| `utilization` | a resource (GPU / pool) over time | `cost_log` |
| `batch` | one scheduled batch / one cost-tree location over time | `request_state`, `cost_log` |
| `backend` | a cost-tree position's selected backend over its input feature space | `cost_log` `slot_input` + `slot_backend` + manifest `backends` |
| `breakdown` | a cost-tree subtree by leaf position | `cost_log` + manifest labels |
| `optimality` | distance from optimal GPU·s as a lower-bound ladder | `cost_log` + manifest + `run_meta` GPU counts + `gpu/spec.json` + unlocked-only `model.work` necessary-work labeler |
| `conservation` | run-wide work accounting | `cost_log` vs `request_slo` |
| `concurrency` | system, pool, or worker request populations over lifecycle time | `request_slo` arrival/terminal events and optional stage-transition timelines |
| `kv` | a KV pool over time | `kv_snapshot` + `run_meta` capacity |
| `alignment-iteration` | one measured iteration joined to one predict case | normalized NSYS + predict `cost_log`/manifest + mapping |
| `alignment-e2e` | one measured/simulated latency distribution | req-frontend replay JSONL + optional vLLM EngineCore request-timing JSONL + sim `request_slo` |
| `alignment-workload` | one scheduler iteration by recorded iteration id; under data parallelism one global step by forward ordinal | full-run vLLM structured iteration metrics (NSYS window anchors the replay segment) + sim `cost_log` |

Under data parallelism `alignment-workload` folds the ranks' records into the
replica's step by **forward ordinal**. Every DP rank runs one model forward per
EngineCore loop pass, a dummy forward when it has no ready work, and every
forward syncs its batch across the ranks, so the k-th forward of every rank is
one global step. Schema-5 metrics (vLLM reference patch 0019) record every
forward with that ordinal, dummies included (`is_dummy`, no work). The fold
pairs ordinals exactly: the ragged ends outside the range every rank covers
are dropped with counts, a gap inside it is an error, a dummy counts as the
rank's participation, and a step every rank ran as a dummy is not a workload
step. The ends can be ragged legitimately: the measurement log starts at a byte
offset taken when the API server reports no in-flight request, while the
EngineCores can still be logging a wave's trailing forwards. A record's window
is the EngineCore's CPU observation, not the GPU forward, so wall clock is only
a check: `meta.measured_dp_fold` reports the per-step start skew and the steps
whose rank windows do not overlap, and the fold fails if one rank's forward k
ends before another rank began waiting on forward k - `max_forwards_in_flight`,
or if two ranks' dummy forwards of one ordinal do not overlap (both enclose the
same DP sync, so a rank renumbered by one forward fails this on most idle
steps). A multi-rank capture without ordinals is refused; recapture it. So is
a rank set other than `0..n` (extraction checks `n` against dp_size), and a
single-rank file that records dummy forwards or only a `dp_rank > 0`: it is
one rank of a DP capture, not a single-EngineCore run.

For a symmetric tensor-parallel alignment, one measured iteration contains one
range set per rank. The analyzer reduces it with the **barrier model**
(`alignment_iteration/barrier.rs`). A synchronizing collective is a barrier:
every rank must arrive before any rank leaves. An iteration is therefore a chain
of short races separated by barriers, and a different rank can win each one.

- A **barrier** is a maximal run of consecutive synchronizing positions
  (all-reduce / all-gather / all-to-all / fused all-reduce+norm, per the mapping
  table's `cross_rank`). Its cost on the path is `max(end) - max(start)` over
  ranks: from the last arrival to the last exit. The earlier arrivals' waiting,
  `collective_skew_ms`, is reported but not on the path, because it coincides
  with the slow rank's busy time, which is already counted.
- A **segment** is the window between two barriers. Each rank's busy time in it
  is the union of its non-collective launches across its streams, clipped to the
  window. The rank with the largest union wins the segment. The window is shared,
  so that is also the rank with the least idle time. The last rank to arrive at
  the closing barrier is reported beside it as the gating rank, with its own gap.

The windows and barriers tile the iteration over every rank, exactly:

```text
wall_ms       = measured_ms + idle_internal_ms + idle_boundary_ms
measured_ms   = critical_busy_ms + collective_ms
critical_busy = measured_kernel_sum_ms - hidden_same_stream_ms - hidden_cross_stream_ms
```

Per-kernel and per-operation rows are each position's share of that path. Within
a segment, the winner's busy union is split by one sweep: sort by start, let the
wider launch win a tie, and give each launch only what no earlier launch covered.
A barrier's net goes to its positions by their own last-arrival-to-last-exit
extent. The rows therefore add up to `measured_ms`. A barrier over only part of
the ranks (a collective inside one data-parallel group) is rejected until a
group-aware barrier is needed.

Idle, collective skew, and the gap between iterations surface only in the
wall-clock `measured_gpu_cycle_ms` (`measured_gpu_cycle_ms - wall_ms` is the
inter-iteration gap, which is negative when iterations overlap). The kernel-align
pass's duty-cycle multiplier `recommended_gpu_time_multiplier = Σ
measured_gpu_cycle_ms / Σ measured_ms` uses the barrier path that timing-predict
models. The pool excludes iterations whose duty-cycle
factor is both above 2.0 and an MAD outlier within its own stage — one host stall
would otherwise reach every simulated iteration through this single constant —
and reports them in `meta.multiplier_excluded_iterations`; see
`alignment/README.md` for why both halves of that test are needed. GPU durations from different ranks are never
summed. `measured_busy_union_ms` remains physical audit evidence and is not the
duty-cycle denominator. The analyzer keeps per-device
populations so rank skew is auditable, and distinguishes raw `rank_launches` from
`replica_calls` (symmetric launches divided by the captured device count). A shared
folded label program is valid only when the parser has proved the exact ordered
kernel sequence is identical across all participating devices.

Schema-v4 inventories may instead assign different folded sequences to disjoint
rank subsets in the same iteration. A row ID then identifies a sequence shape,
not a logical occurrence. For mapped work, the analyzer joins matching
`(phase, operation, physical category, per-device category-local ordinal)` rows
across those subsets before the cross-rank reduction. The category-local ordinal
prevents a rank-specific auxiliary kernel from shifting all later work onto the
wrong occurrence. It retains the original rows for mapping and unmapped-work
audits; unmapped rows are never guessed into a logical occurrence. The joined
rows may carry different tuned physical kernel names when uneven rank-local
shapes select different specializations. Their `cross_rank` semantics must still
agree. The joined breakdown exposes all source row IDs and
physical kernel names instead of treating one rank's specialization as the
logical identity.

### Concurrent CUDA streams

Ranks are not the only axis on which measured work happens at once. Within one
device a framework may use several CUDA streams — vLLM's Qwen3-Next overlaps the
shared expert with the routed experts during decode — and the normalized capture
carries each stream as its own **track**: kernels are serialized track-major
(tracks ordered by first launch), the folded inventory holds one program per
track, and both the labeling walk's ordered-neighbour evidence and the analyzer's
positional validation stop at a track edge.

Adding literal kernel durations would count overlap twice. The segment winner's
busy time is a union, and what the union removed is split by who covered it.
Each covered stretch is charged to the launch holding the running maximum end,
which started no later and so covers the whole stretch alone.
`hidden_same_stream_ms` is coverage by an earlier launch on the same stream
(PDL, which may include `griddepcontrol.wait` residency, i.e. hidden launch
latency). `hidden_cross_stream_ms` is coverage from another stream.
`hidden_under_collective_{same,cross}_stream_ms` is non-collective work that ran
inside a barrier window on the last rank to leave. That time is already inside
`collective_ms` and is not subtracted again.

Independently of the path, every measured kernel row carries `overlap`: its
launches' duration and how much of it overlapped any other launch on the same
device, only same-stream launches, or only other-stream launches. The timeline
payload goes further and names each overlapping partner position per launch
(`measured.kernels[].ov`). A shared stretch appears on both sides of a pair, so
these are diagnostics, not a decomposition.

The sampled breakdown draws the streams of the rank that owns the most critical
busy time. Material tracks get their own compact row; small tracks are preserved
in one explicit aggregate row rather than creating hundreds of mostly empty
labels. This is **evidence about the measured schedule, not an instruction to the cost
model** — and specifically it must not become a `CostNode::Max`. Every
`Max` in the simulator is a cross-rank fan-out of interchangeable replicas: the
attribution below forwards only its critical child, and the `optimality` ladder's
R2 rung folds `Max → mean` and calls the residue *imbalance*. Two different
computations sharing one GPU are neither interchangeable nor balanceable, so the
cost model writes them as `CostNode::Parallel`. It aggregates like `Max`
(the last stream to end, work summed; same-device contention slows both while they
overlap, see `simulator/engine/src/timing/COST_TREE.md`), but `optimality` keeps that rule
on every rung, so stream overlap never reads as imbalance.

`deepseek_v4_vllm_serial_streams` keeps the same leaves and cross-rank DP4/EP4
`Max` nodes as `deepseek_v4_vllm`, but lowers every same-device source fan-out
to `Sum`. It is the serialized-stream counterfactual for timing comparison.

The alignment trio is separate not by deployment but by **source scope** (see
below): it reads an alignment manifest instead of a plain run directory.

The simulated side of `alignment-iteration` uses the same CostTree semantics as
the headline prediction. `Sum` forwards attribution to every child, `Scale`
multiplies its child, and `Max` or `Parallel` forwards the critical child (`Parallel` also the
time the other stream adds by contention); an exact tie deterministically selects the first child. Per-kernel and per-operation
simulated contributions therefore sum to `total_time_ms`, not to the raw sum of
every parallel leaf. The latter remains only as a mapping-coverage audit value.

## Applicability, scope, and intent

Three independent decisions, never collapsed:

- **Applicability** (`Applies` on each subject) is intrinsic to
  `(metric × deployment)` and is the **only** place deployment knowledge enters the
  analyzer. The analyzer reads the deployment as a bare string from `params.json`
  and self-selects: a Tier-1 uniform-envelope metric is `Applies::All` and stays
  deployment-blind; a deployment-shaped metric names the deployments it understands
  and `select` drops it (with a note) elsewhere. Never branch on deployment inside
  a shared metric — move the concern to its own gated subject instead. Because
  applicability lives with the metric, `analyze run <dir>` on any run "just works".
- **Scope** (`Scope::{Run, Alignment}`) gates the **source envelope**, not
  deployment: `analyze run` selects only `Run` subjects, `analyze alignment` only
  `Alignment` subjects. There is no second alignment registry.
- **Intent** (which applicable subjects to actually run) lives at the
  launcher/preset and can only *narrow within* what is applicable — it never
  overrides applicability into running a nonsensical metric.

## Performance budget

`analyze run` scans a run's parquet, and a large real run holds millions of
`cost_log` rows / hundreds of millions of slots. Subjects run **concurrently** over
a shared read-only DataFusion session, and each subject's own wall time is recorded
(`reports/analyzer_timing.json`), so a slow subject is a visible regression rather
than one hidden behind the others. **A large run stays well under 10 s; treat 30 s
as a hard ceiling.** Keep it there by pushing work down — the direction matters, not
any specific constant:

- **Do the reduction in SQL.** Push `WHERE` / `GROUP BY` / aggregation into the
  DataFusion query and pull back only the small reduced result; never `SELECT`
  millions of rows into Rust to loop.
- **Downsample distributions.** Emit a CDF as a bounded, evenly-spaced curve, not a
  per-sample array — visually identical, tiny JSON.
- **Shard interactive detail.** A page bootstrap artifact contains bounded
  summaries and byte-range indexes. Per-iteration rows and folded alignment
  programs live in JSONL shards and are fetched only after the user selects
  them; HTTP compression is supplementary and never a substitute for avoiding
  a hundreds-of-megabytes browser parse.
- **Stride-sample slot-scale data.** When even the aggregation spans hundreds of
  millions of slots, sample a subset of iterations (a temporal stride) and compute
  the distribution exactly over that sample; log what was sampled, never silently
  drop data.

If none of these gets a large run under budget, that is a signal to change the
payload shape or pre-aggregate on the sim side, not to ship a slow subject.

## Launcher integration

Analysis is **best-effort** end to end — a missing analyzer binary, a failed
handoff, or a failed subject never fails a completed run. The launcher builds the
analyzer crate explicitly (a failed build warns, does not block), and after each
successful run it runs the Rust `analyze run` then the Python `render`. A run's
subject selection is a durable preset key (`analyze_subjects`, omitted = all
applicable); `--no-analyze` is the transient "skip it this time" switch. In a
managed UI run, an explicit non-empty selection is completed with the aggregate
baseline (`slo-general`, `throughput`, and `utilization`). This keeps the standard
Analyzer panels populated even when an Agent narrows additional analysis to the
metric needed for its immediate answer. Direct development invocations preserve
the preset selection exactly.
When optimality is selected, launcher first computes its `batch_locked` variant
and then performs the normal unlocked analysis pass, so both policies are
available to viz-ui without rerunning simulation. The final
`analyzer_timing.json` belongs to the normal requested-subject pass.

## Cross-run sweep analysis

A launcher sweep is one explicit experiment envelope above ordinary run
directories. The launcher owns its coordinates because only expansion knows
which bindings formed the sweep; the analyzer owns collection of the already
computed per-run scalar reports. Neither side discovers membership by scanning
nearby directories.

The launcher writes `<experiment_dir>/sweep_manifest.json` before aggregation:

```json
{
  "schema_version": 1,
  "axes": ["request_rate", "tp_size"],
  "runs": [
    {
      "path": "rate40_tp2/simulation",
      "coordinates": {"request_rate": 40.0, "tp_size": 2},
      "labels": {}
    }
  ]
}
```

`axes` preserves launcher-DSL declaration order. Every run path is relative to
the experiment directory and membership is exactly the listed set; an analyzer
must reject absolute paths, traversal, duplicate coordinates, missing
coordinates, and paths that resolve outside the experiment. Different
experiment directories are never merged automatically.

If copied experiment directories retain the same launcher-issued
`experiment_id`, the service treats them as aliases of one opaque aggregate
identity rather than publishing an invalid duplicate route. It keeps the first
entry under the normal catalog priority (newer experiment date, then newer
artifact update time), with stable workspace/name/path tie-breakers. Catalog
discovery and `GET /api/analyzer/v1/sweeps/{sweep_id}/subjects/sweep/payload` resolve through this same
canonical entry. The directories are not merged and their members are not
combined.

A discovered run not claimed by any valid `sweep_manifest.json` is published as
its own **singleton aggregate**. This is a one-member envelope with `kind:
"singleton"`, zero axes, empty domains/coordinates, and the same scalar metric
descriptors as a sweep. It is never grouped with sibling runs or promoted into
a synthetic sweep. Runs already claimed by a manifest appear only through that
manifest-defined experiment, not again as singleton entries.

An `old-logs` directory is an archive boundary and is excluded from active run,
sweep, and singleton discovery. Moving an experiment there removes it from UI
catalogs without deleting its artifacts.

Aggregate catalog entries also publish bounded selection metadata derived from
their claimed runs' `raw/params.json`: the normalized experiment date from a
leading `YYYYMMDD` log-directory component, unique deployment tags, and unique
trace basenames. Manifest aggregates union metadata only across their declared
members; singleton aggregates use only their one run. Missing or malformed
params yield empty metadata instead of failing catalog discovery. The catalog
sorts by experiment date descending, then artifact update time descending;
entries without a dated experiment name sort after dated entries.

Repeated launcher invocations may extend the manifest only when they target the
same experiment directory and declare the same ordered axis list. The launcher
then upserts members by relative run path. A different axis list is a different
experiment envelope and must use another directory; silently combining the two
would make coordinate uniqueness and plot geometry ambiguous.

`analyze sweep <experiment_dir>` reads only `summary.json` plus the existing
`slo-general`, `throughput`, and `utilization` reports from each member. It does
not rescan parquet or invent a second definition of those metrics. Missing or
unfinished member artifacts become explicit lifecycle states and null metric
values rather than failing the whole sweep. Outputs use the normal analyzer
layout at the experiment root:

- `reports/sweep_summary_report.json` — one scalar row per member run;
- `payloads/sweep_metrics_grid.json` — ordered axes, coordinate domains, rows,
  and metric display metadata for the renderer.

The renderer is dimension-generic. One axis produces line plots; two axes
produce scalar heatmaps; with three or more axes, the first two remain the
heatmap axes and every coordinate combination of the remaining axes is a facet.
Facet panels use a near-square row/column layout. Missing grid cells remain
blank and are never interpolated. Constraints, verdicts, inquiry text, and
agent state are not sweep-analysis inputs.

The read-only UI service publishes sweep analysis as a separate protocol-v1
resource family:

- `GET /api/analyzer/v1/sweeps` discovers experiment envelopes containing
  `sweep_manifest.json` plus unclaimed singleton runs below the configured logs
  roots. Each catalog entry has an opaque `sweep_id`, `kind` (`sweep` or
  `singleton`), display name, ordered axes, member count, aggregate status,
  experiment date, deployment/trace filter values, and payload href.
- `GET /api/analyzer/v1/sweeps/{sweep_id}/subjects/sweep/payload` projects the existing
  `sweep_metrics_grid.json` for a manifest sweep. For a singleton it projects
  the same bounded scalars directly from that run's existing summary and
  analyzer reports; neither path rescans parquet.

The HTTP projection never exposes `meta.experiment_dir` or member filesystem
paths. When a manifest member resolves to a discovered run, its payload row
contains that run's opaque `run_id`; missing members retain `run_id: null`.
Clients may use this id for drill-down but must not infer run identity from
labels, coordinates, or hrefs. A manifest without an aggregate payload remains
visible as `pending`, so incomplete analysis is distinguishable from an empty
logs root.

## Timing-prediction resources

Offline timing prediction is a first-class Analyzer resource, not a simulation
run with invented deployment topology. The launcher writes
`prediction.meta.json` beside the snapshotted prediction config and cases file:

```json
{
  "schema_version": 1,
  "prediction_id": "p_...",
  "selector": "iter",
  "arch_type": "llama3_dense",
  "gpu": "NVIDIA H200",
  "gpu_count": 1,
  "config_file": "predict_llama3_8b_iter.json",
  "cases_file": "prediction.cases.json",
  "case_count": 2
}
```

`prediction_id` is created before execution and remains stable for that artifact.
A managed launcher reports the same id to the conversation backend; a direct
launcher invocation still writes it, so Analyzer discovery never depends on a
conversation or on a filesystem path exposed to the browser.

The Rust predictor also writes `raw/prediction_provenance.json` with the selected
GPU name and the concrete L4 model's `gpus_per_replica()`. The launcher copies
that physical extent into `prediction.meta.json`; it never derives the value from
TP/DP/EP fields and never manufactures simulation `run_meta.json` for a
prediction.

The public hierarchy is:

```text
prediction -> case/iteration -> operation -> CostTree -> kernel
```

It deliberately has no deployment, pool, or worker resource. The predictor's
parquet and manifest still contain one physical cost-log source because exact
CostTree replay needs a matched log/manifest pair. Analyzer discovery requires
exactly one such source for a prediction artifact and treats it as an internal
`CostLogSource`; it must not publish the source's simulator-facing pool/worker
labels or manufacture topology from them. Simulation worker routes construct the
same internal source from their real selected worker. This is the only shared
boundary between the two resource families.

The launcher may also write `raw/params.json` for a prediction. That file is a
private compatibility projection containing only the selected model/GPU needed
by the model-aware necessary-work labeler; it is not a deployment snapshot and
must not be used to publish a prediction pool or worker hierarchy.

The read-only protocol is:

- `GET /api/analyzer/v1/predictions` lists bounded prediction descriptors by opaque id.
- `GET /api/analyzer/v1/predictions/{prediction_id}/descriptor` returns selector,
  architecture/GPU provenance, lifecycle, and detail hrefs.
- `GET /api/analyzer/v1/predictions/{prediction_id}/subjects/cases/payload?offset=&limit=` pages the
  snapshotted case inputs together with their exact operation summaries.
- `GET /api/analyzer/v1/predictions/{prediction_id}/subjects/{subject}/{report,payload}` returns any
  other subject's report or payload as `analyze run` wrote it into the
  prediction's directory, named by the subject registry: `available: false`
  for a subject that does not apply to a prediction, 404 for one that did not run.
- `GET /api/analyzer/v1/predictions/{prediction_id}/cases/{case_id}/operations/{operation_id}/subjects/cost-tree/payload`
  reconstructs one exact tree, with `time_share`: the operation's critical-path
  composition (`kernel_time_ms`, `segments`, `kinds`), attributed as
  `kernel-time-share` attributes each row. A leaf carries its slot time
  (`base`); every container carries its own wall time (`ms`), and a `max` or
  `parallel` its critical child's index (`critical`), both from the Analyzer's
  fold (`node_time`, `critical_child`), so the UI never re-derives them. The run
  route below returns the same tree.
- Kernel-throughput and exact-iteration optimality routes hang below the same
  selected case/operation identity. Prediction-level kernel-input-distribution
  remains a bounded Analyzer subject.

The case index is the only prediction selector. When a case contains one
operation, the UI selects it automatically; a future multi-operation case may
show an operation selector without changing CostTree identity. The UI reuses the
same CostTree canvas, kernel inspector, throughput, input-distribution,
critical-path breakdown, and optimality views as a simulation run. It does not
reuse or render simulation topology, worker aggregate metrics, or the global
wall-clock timeline.

Agent consumers reuse this same read-only protocol rather than receiving a
second metric API. A generic Analyzer MCP adapter may expose GET access below
`/api/analyzer/v1/`, but it must accept only relative Analyzer paths, reject traversal
and arbitrary origins, and bound response size and request time. It never
recomputes metrics. An Agent uses an explicit UI or managed-workflow resource ID
when available. Otherwise it may inspect the newest-first discovery catalog:

- `GET /api/analyzer/v1/sweeps?status=ready&limit=5` returns bounded candidates;
- `GET /api/analyzer/v1/sweeps/latest` returns the same catalog envelope with the newest
  ready candidate, if any; and
- `GET /api/analyzer/v1/sweeps/{sweep_id}/subjects/sweep/payload` reads the selected exact result.

`status` accepts `ready` or `pending`; `limit` accepts `1..=100`. Catalog order
is experiment date descending, then artifact update time descending. The Agent
must compare display name, ordered axes, deployment, trace, status, and time
with the user's request. Latest is a convenience candidate, not a semantic
choice made by the backend.

In a managed UI turn, the adapter may project an exact sweep payload into a
smaller citation-adjacent evidence block after registering the full payload
with the conversation backend. This is a transport projection only: every raw
value and unit remains Analyzer-owned, and registration/navigation targets do
not enter Agent context.

The adapter has two explicit source modes. `workspace` starts or reads a
loopback-only Analyzer over the current Agent workspace logs; `host` reads the
configured shared Analyzer origin. Source selects data location, not ownership
authorization. A current capability may cite a ready resource produced by any
conversation/turn in the same workspace; producer identity remains provenance.
Cross-workspace registration remains forbidden.

The long-lived UI service may replace static `--logs-root` flags with
`--workspace-registry <registry.json>`. That registry is generated by the
conversation backend and contains stable workspace ids plus active/archived
logs roots. The service reloads it for discovery, scans only active workspaces,
and publishes `workspace_id` on every run/sweep catalog entry and payload.
Opaque `run_id` and `sweep_id` are therefore interpreted only together with
their workspace id; clients must not resolve an id against another workspace.
Static `--logs-root` roots are named `w_root_0`, `w_root_1`, ... in flag order,
the same `w_*` form a registry id must take, so a client addresses either kind
of workspace the same way.

A managed Launcher run writes `experiment.meta.json` at the experiment root:

```json
{
  "schema_version": 1,
  "experiment_id": "e_...",
  "origin": {
    "kind": "managed",
    "workspace_id": "w_...",
    "conversation_id": "...",
    "turn_id": "...",
    "job_id": "j_...",
    "role": "implementer"
  }
}
```

When this file is present and valid, its `experiment_id` is the sweep catalog
identity. Legacy/direct experiments without it keep the deterministic
path-derived id. The Analyzer remains read-only: capability checks, allowed
logs roots, job lifecycle, and conversation-to-experiment relationships belong
to the shared backend and Launcher bridge.

The workload overview resolves `workload.trace_files` against the configured
logs root. Launcher output may be either logs-root-relative (`trace/<file>`,
`<experiment>/trace/<file>`) or workspace-relative with the logs-root basename
as its prefix (`logs/<experiment>/trace/<file>` when `--logs-root logs`). The
resolver tries the direct relative path first and only then strips that exact
basename prefix. Every component must remain normal (no absolute path or
traversal), the path must pass through a directory named `trace`, and the
canonical regular file must remain below the configured logs root. The UI
service must not assume that every launcher trace is under one root-level
`trace/` directory.

## Kernel profiling and measurement resources

L1 kernel profiling and trend measurements are first-class Analyzer resources,
peer to runs, sweeps, and timing predictions. The read-only protocol is:

- `GET /api/analyzer/v1/kernel-profiles` discovers `kernel_profile` artifacts by opaque
  id (`kp_<uuid>`), workspace-aware, ignoring `old-logs`, rejecting duplicate or
  invalid ids.
- `GET /api/analyzer/v1/kernel-profiles/{profile_id}/descriptor` returns kernel
  kind/table/backend/metric family, explicit GPU provenance (requested DB cache
  key, worker-observed physical GPU, `measurement` vs `cache_key` source),
  lifecycle, and the curve href.
- `GET /api/analyzer/v1/kernel-profiles/{profile_id}/curve` serves the immutable
  `curve.json` enriched with per-row hardware ceilings (see below); the artifact
  file is never rewritten.
- `GET /api/analyzer/v1/kernel-measurements` discovers `kernel_measurement` artifacts
  (`km_<uuid>`), workspace-aware with the same id hygiene.
- `GET /api/analyzer/v1/kernel-measurements/{measurement_id}/descriptor` exposes the
  declared shape, duration, telemetry, GPU provenance, and summary/plot hrefs.
- `GET /api/analyzer/v1/kernel-measurements/{measurement_id}/summary` serves the existing
  `summary.json` artifact (`schema_version` 1, passthrough).
- `GET /api/analyzer/v1/kernel-measurements/{measurement_id}/plots/{plot_name}` serves a
  declared image. The plot path accepts exactly one normal component and only a name
  the resource declares, so traversal and undeclared files are impossible.
- `GET /api/analyzer/v1/hardware/gpus?name=<gpu_name>` resolves the GPU spec catalog.
- `GET /api/analyzer/v1/kernel-kinds` serves each kernel kind's `title` and `category`
  from its DOC (`profiling.db.doc.kind_vocabulary`) and the categories in order. The UI
  names and groups kernels by it and keeps no kind table of its own.

The Python profiling artifact path owns the metadata and never depends on a
conversation backend (direct development runs also write resource identity).
Managed kernel jobs register before any official artifact is written, carrying
`analyzerResourceId` so the backend owns only lifecycle/ownership. Metadata is the
Analyzer discovery source of truth; `kernel-profile.meta.json` declares
`schema_version`, `profile_id`, kernel provenance, GPU cache key / observed
physical name / count, provenance source, mode, args, `created_at`, and artifact
file declarations. `kernel-measurement.meta.json` additionally declares
`summary_file`, `plots`, and the written artifacts.

### GPU provenance contract

GPU identity belongs to the execution layer (`local_worker` → `ChunkResult`
boundary); runners still return only `ComputeMetrics` / `CommMetrics`. The worker
reports the physical GPU it ran on; the requested cache key keys the DB row. A
measured job fails when the requested cache key and the observed physical GPU cannot be
resolved to the same canonical SKU through `gpu/spec.json` exact name/aliases. A
cached-only job keeps its cache key and records `provenance.source = cache_key`
without fabricating an observed GPU.

### Hardware contract

`gpu/spec.json` is the only source, matched by exact case-insensitive `name` /
`aliases` — no fuzzy lookup, no web fallback, and unknown GPUs are explicitly
`unmatched`/`unavailable`, never defaulted to a SKU. Only its
`compute_capability` and `sm_count` reach the timing path (capability-keyed
rules such as vLLM's FlashInfer all-reduce budget, and the wave size of kernels
that run one CTA per row); kernel times come from `profile.db`. Bandwidths are bytes/s and `interconnect_bandwidth_gbps` is
BIDIRECTIONAL; the derived one-way rate is exactly half. TFLOPS are DENSE (no
2:4 sparsity). H200 BF16 resolves to dense 990 TFLOP/s, HBM 4800 GB/s, NVLink
4.0 900 GB/s bidirectional and 450 GB/s one-way.

### Curve hardware bindings

The curve endpoint enriches (does not modify) `curve.json` rows/series:

- compute `tflops` rows use that row's dtype dense peak; `memory_bandwidth_gbps`
  rows use the HBM peak; `time_ms` and `energy_j` have no universal theory line
  and are `unavailable`.
- point-to-point comm (`p2p_*`) `algbw_gbps`/`busbw_gbps` use the one-way
  interconnect peak; collective comm `busbw_gbps` uses the bidirectional peak while
  collective `algbw_gbps`, `time_ms`, and `energy_j` stay `unavailable`.
- dtype and GPU are resolved from `gpu/spec.json` exact case-insensitive
  `name`/`aliases`. A `None`/unmatched dtype or GPU yields an explicit `reason`,
  never a fabricated line; because dtype may be a sweep axis, limits vary per row.

### Legacy migration

Legacy snapshot dirs with the old `job.meta.json` + `curve.json` (no new
metadata) stay discovered as `kp_legacy_<hash>` where the hash is a normalized
sha256 of `workspaceId + relative artifact path`. Old measurements are discovered as
`km_legacy_<hash>` only when `summary.json` has a complete, verifiable signature.
Legacy results lacking a reliable GPU still display their data with
`gpu_provenance: unavailable` and no hardware limits; the current host is never
inferred.

## Relationship to other docs

For the code-matching module reference and the canonical per-subject catalog, see
[`analyzer/README.md`](../analyzer/README.md); for where the analyzer sits in the
layer stack, see [architecture.md](architecture.md); for the step-by-step of adding
a metric, use the `add-analyzer-subject` skill.
