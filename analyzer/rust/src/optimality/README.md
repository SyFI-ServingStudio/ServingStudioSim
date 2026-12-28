# `optimality` — how far a run is from optimal GPU usage

Emits a **sub-optimality waterfall** in unit **GPU·seconds** (= wall time × the
worker's physical GPU count). Optimal = the minimal GPU·s to do the same work
with no idle, perfect load balancing, and kernels at their best batching / rate.
Rather than one optimal, a **ladder of increasingly-idealized lower bounds**, so
each successive gap is an attributable source of sub-optimality:

| Rung | leaf value / structure | gap vs previous = cause |
|---|---|---|
| R0 Real            | `span × G`            | — (GPU·s actually held) |
| R1 Busy            | `Σ total_time × G`   | **idle** (scheduler gaps) |
| R2 Balanced        | real times, rank `Max`→mean, stream `Parallel` kept | **imbalance** (DP/EP straggler) |
| R3 per-config best | unlocked: selected grid-peak throughput; locked: R2 unchanged | **batching** |
| R4a sustained limit | active regime's work unit / back-to-back GEMM (same dtype class) or large-copy rate from `gpu/spec.json` `sustained`; network: the R4b rate | **kernel gap** |
| R4b achievable peak | active regime's work unit / best measured `single_gemm` (same dtype class) or ≥1 GiB copy; network: the kind's best grid bus GB/s over the configs in this run's manifests | **power gap** (power-capped clocks) |
| R5 hardware limit  | active regime's work unit / matching GPU-spec peak; network: one-way interconnect (half the bidirectional `interconnect_bandwidth_gbps`); cross-node (`p2p_inter`, NIC fabrics): R4b, as `gpu/spec.json` has no inter-node bandwidth (caveat) | **hardware gap** (best measured ↔ spec) |
| R6 segmented necessary | sum of per-location semantic rooflines + routed-expert leaves' own R5 | **redundant work** |
| R7 scope-fused necessary | fused semantic roofline within the allowed batch boundary | **fusion** |

A routed-expert leaf (its kind's DOC declares `routed_experts`;
`prepare::mark_routed_experts`) is the exception to "R6/R7 come from
`model.work`": the labeler sends routed rows with zero work, and the fold keeps
each such leaf's R5 contribution (`fold::RoutedWork`, split by compute/memory;
for a fused dispatch/combine kind only the local part, `LeafLimits::routed_share`)
as necessary work. It is anchored like R5 (`KernelRungs::routed`) and added to
its location (`KernelNecessaryWork::add_routed`) and to both floors at every
scope (`Floors::add_routed`, scoped `routed_gpu_s`). Without the kind vocabulary
R6/R7 are withheld.

A fused EP MoE leaf hides routing imbalance inside one leaf (its time is the
busiest rank's), so the simulator logs `slot_routing_imbalance_ms`: its time
above the same call under forced-balance routing, with that balanced call's
FLOPs/bytes. Every rung from R2 takes `slot_time_ms − slot_routing_imbalance_ms`
(`fold::balanced_time_ms`); rows carrying a value are folded once more at
observed times, and the difference is `imbalance_routing`, the routing part of
`R1 − R2`: cross-rank imbalance plus within-rank expert skew, since the
reference is uniform over every slot (level field beside `imbalance`, per kernel `routing_imbalance`). See
`doc/components/optimal_analyze.md`, "Routed-expert imbalance inside a fused EP
MoE leaf". A log without the column folds as before.

A communication leaf (`prepare::is_communication_kind`, the one list) is an
ordinary leaf whose resource is the network: its bytes moved per GPU are divided
by a link rate at every rung, and R6/R7 count it as unnecessary work (an ideal
single device moves nothing). A kernel that fuses communication into compute
stays a local leaf; its kind's DOC declares `fuses_communication`. Its kind
module's `work(args)` (`profiling/db/work.py`) supplies the half its profile row
lacks (FLOPs and HBM bytes for a fused GEMM + collective, network bytes for a
MoE layer that dispatches its own tokens), so it logs FLOPs and HBM bytes like
any local leaf, and its network bytes come back as FLOPs (or HBM bytes) times
the config's `network_bytes_per_flop` / `network_bytes_per_byte` from
`raw/kernel_grid_peaks.json`. Each rung is `min(rung above, max(local limit,
network bytes / one-way interconnect))` (`fold::leaf_limits`). A mixed MMA's
compute peak is its wider operand's: a config's wider `activation_dtype`
overrides the marked weight dtype (MXFP8 x MXFP4 mega MoE runs at FP8).

Buckets telescope and sum exactly back to Real, drawn as a stacked bar at five
levels — cluster / pool / worker / iteration (idle 0 by construction) / per-kernel.
For both run-level modes, the independent `model.work` labeler adds segmented and
scope-fused necessary-work bounds below R5. The R5 green band then splits into
`excess_over_necessary`, `fusion`, and `hardware_necessary`; their sum remains
exactly R5. Unlocked mode may compose work into a saturated batch. Locked mode
preserves every observed iteration boundary: equal shapes are deduplicated only as
an evaluation optimization, then restored by occurrence weighting before rollup.

Speculative GLM-5.2 uses the executed draft/verify trajectory as its workload:
rejected candidates remain necessary work. Raw request geometry in `groups`
preserves query width, per-request sparse saturation and the MTP stages before
Python derives work from the model config. Speculative shapes bypass the ordinary
scalar affine approximation. Location maps cover index-share/full-index recurrent
passes and the single-draft layout, for TP4 and TP8. FP4 target experts, BF16 MTP
experts and FP8 index logits retain distinct hardware peaks through attribution.
Historical logs without the required geometry remain unavailable rather than
being interpreted as single-token decode workloads.

The payload also carries per-worker kernel rung ladders. Its R0/R1 bars reuse
the additive R2 kernel baseline and append two explicit aggregate chunks
(`imbalance = R1-R2`, `idle = R0-R1`); R2..R5 carry each location's attributable
value. The renderer keeps a kernel's color across all seven bars and connects it
with a ribbon, without pretending the two aggregate gaps have a per-kernel
critical-path attribution. In unlocked mode each worker workload is saturated by
scaling its compressed additive totals 10,000× and normalizing the label back. This
is the efficient equivalent of summing saturated iterations once each semantic op's
bound has stabilized. The analyzer maps the label to locations as R6 segmented
necessary work and retains R7 scope-fused work as an aggregate-only rung. In locked
mode it evaluates both rooflines for each distinct fixed-batch shape before weighting
and addition.

The analyzer—not the UI—then reduces complete worker ladders into explicit pool and
cluster `aggregate_kernel_ladders`. R0..R5 GPU seconds are additive. For unlocked
composition, the reducer adds each location's `(FLOPs, bytes)` first, then reevaluates
the location rooflines for R6 and one scope-wide roofline for R7; a pool or cluster
R7 is therefore not `Σ worker R7` when active bounds differ. For locked composition,
the allowed boundary is each observed iteration, so the reducer adds the already
evaluated worker R6/R7 values and never lets a compute-bound iteration offset a
memory-bound one. It checks every scope before emission: `Σ_location R2..R6` must
match the corresponding scope rung, and `R6 = R7 + fusion`. The UI only selects the
requested scope and renders it.

The UI service exposes two separate on-demand contracts for one selected
`(pool_tag, worker_id, iter_id)`: a complete one-row waterfall and a per-kernel
ladder. Both fold every matching row rather than sampling and define
R0=R1 because an individual iteration has no scheduler holding-span boundary;
`R1-R2` remains one aggregate imbalance chunk. In both modes, the waterfall
reconstructs that iteration's workload from `groups` and splits R5 at the segmented
and fully fused necessary-work floors. Locked mode labels the exact batch. Unlocked
mode replicates each independent batch entry 10,000 times, labels that large-batch
counterfactual, then divides every result by 10,000; it never multiplies sequence length.

For an exact iteration, a versioned semantic-location map provides the attribution
rule. The independent labeler emits minimum FLOPs/bytes per semantic
operation; the map assigns each row exactly once to a location. `call_locations.rs`
first gives every slot, which the simulator names by its call, the location its call and
its layers (`slot_origins`) belong to (`model/work/README.md`).
Maps are selected by both model `arch_type` and the exact non-communication
manifest location set, because unified and PD layouts may share one model arch
type while using different location namespaces.
Only a complete, reconciling map extends the kernel ladder with a
location-attributed segmented-necessary rung. Otherwise the endpoint remains the
unchanged R0..R5 ladder and records a caveat. Per-location redundancy is
`max(R5 - necessary, 0)`; the opposite sign is retained as `under_accounted`
rather than clamped away. Because R5 is stride-sampled while R6 uses exact groups,
the payload retains the positive raw difference but classifies it as material
`under_accounted_gpu_s` only when it exceeds 0.5% of R6.

## Files

The subject is split by pipeline stage and aggregation tier — `mod.rs` is a thin
hub (module doc + shared rung constants/helpers + `pub use run::run_optimality`):

- `run.rs` — orchestration. `run_optimality` reads `cost_log`, manifests,
  `run_meta` GPU counts and `gpu/spec.json`, wires the stages below, and assembles
  the report/payload JSON (+ the `unavailable` degrade paths, `definitions`).
- `prepare.rs` — preparation. Interns every manifest leaf into a global location
  and precomputes each `(pool, worker, section)`'s tree + rate ceilings
  (`build_section_fold_plans`); no folding here.
- `fold.rs` — the algorithm. Exact R0/R1 SQL sums (`read_exact_worker_totals`) + the
  stride-sampled R2..R5 balanced-fold hot loop (`accumulate_fold`,
  `leaf_selected_throughput_ms`).
- `levels.rs` — the worker / pool / cluster tiers. `assemble_tiers` turns the fold's
  per-worker accumulators into named R0..R5 values and rolls them up; `levels_json`
  + `level_entry_json` + `rung_report_json` emit the level/report JSON.
- `kernel.rs` — the kernel tier. Per-location bars (`kernel_levels_json`, single-leaf so
  only batching/kernel gap/power gap/hw), the report's `worst_batching`, and the
  per-worker kernel rung ladders.
- `call_locations.rs` — names each manifest slot after its semantic location, from its
  call and the layers it prices, or gives the reason a worker has no attribution.
- `ladder.rs` — typed kernel-ladder/work domain and the sole worker → pool →
  cluster reducer. It serializes at the publication boundary only. Unlocked parents
  recompute R6/R7 from additive work; locked parents add child rooflines that were
  already evaluated at fixed-iteration boundaries.
- `grid_peaks.rs` — the R3 ceiling. Enumerates unique `(kind, config)` from the
  manifests, asks the simulator for each config's fitted-grid peak rate in one
  batched `kernel-query peak` call (including maximum grid arithmetic intensity,
  used with the GPU ridge point to select one throughput basis), caches it as
  `raw/kernel_grid_peaks.json`. Absent + un-generatable → R3 = R2 with a caveat.
  Every `analyze run` consumer (both batch modes, `kernel-limits`) loads or
  generates it; generation is serialized per process, so the concurrent subjects
  query once and read the same file.
- `achievable.rs` — the R4b ceiling. Runs `python -m profiling.db.achievable` once
  in the owning checkout for the run's GPU (best `single_gemm` TFLOP/s per dtype,
  best elementwise copy GB/s at ≥1 GiB, outliers excluded) and caches it as
  `raw/achievable_peaks.json`, keyed by GPU name. `prepare.rs` caps each rate at
  the spec peak, so R5 is unchanged. Absent → R4b = R4a with a caveat; the exact-
  iteration service path reads the cached sidecar only.
- `spec.rs` — the R5 hardware ceilings and the entry's `sustained` rates for R4a
  (measured by `gpu/measure_sustained.py`; absent → R4a = R4b with a caveat).
  `DtypeClass` also keys R4a's and R4b's GEMM rates. Resolves the run's `gpu_name` to a `gpu/spec.json`
  entry by its explicit `aliases`, then dense peak TFLOP/s by dtype + HBM GB/s.
- `floors.rs` — bridge to the independent `model.work` labeler. One batched call computes
  unlocked per-level/saturated-worker labels or deduplicated fixed-iteration labels;
  exact-iteration detail uses the same contract. Transport failure degrades the
  request, while one unsupported/heterogeneous scope degrades only that scope to the
  plain R5 ladder. Locked responses expose shape, iteration, affine-basis, and direct
  fallback counters in payload meta. A PP stage gets its share of the whole model's
  label (see `pipeline.rs`); a pipelined pool's floor, and the cluster over it, are the
  sum of its stages' floors and are never labelled as one pooled workload. Equal
  locked compositions within a pool (every stage of one pipeline) are sent once.
- `pipeline.rs` — PP stage identity. Reads each stage worker's index and `[start,
  end)` decoder layers from its manifest root label (`"... pipeline stage <i> of <N>
  ... [layers <start>..<end>..."`, the label `tools/pp-layer-balance` also reads) and
  checks that each pipelined pool's stages are exactly `0..N` and tile from layer 0.
- `location.rs` — strict exact-iteration semantic-location mapping. It validates
  complete coverage, computes per-location `max(FLOPs/TFLOPS, bytes/BW)`, and
  attaches R6 plus redundant/under-accounted diagnostics atomically. A PP stage uses
  the whole-pipeline map of its arch type restricted to the locations the stage ran; the
  coverage check is unchanged.

## Offline scoped analysis

`analyze optimality-scoped <run_dir> --path <path>` (or `--label <label>`) is a
separate, CPU-only report path for one CostTree subtree. The path grammar is
`[section/]child/child/...`, where `section` is the manifest section name and
each child is a zero-based ordinal among that node's children. `root` may be
used after the section name, so `iter`, `iter/root`, and `iter/1` select the
`iter` root, the same root explicitly, and its second root child respectively.
When the section is omitted it must resolve unambiguously. `--label` matches
the node label exactly; `section::label` qualifies a label whose text occurs in
more than one section. Supplying both flags is allowed only when they resolve
to the same node. No-match and ambiguous selectors are errors.
Every layer is labelled `layer` (or `micro_batch`), so select its layers by
`--path`.

The command recursively includes every descendant leaf, including leaves below
`Scale` nodes, and writes only
`reports/optimality_scoped_<slug>.json` (`--batch-locked`, or `mode=batch_locked`
on the service routes, selects the locked ladder). The report contains
`selection`, `rungs`, `omitted_rungs`, and `provenance`. `rungs` is the
whole-run ladder for the subtree, all in GPU·seconds: `r0_measured` (the
selected node's CostTree wall fold times its physical-GPU count, read from
`run_meta.json` workers or a prediction's `prediction.meta.json` `gpu_count`),
`r1_busy` (= R0: a subtree runs inside one iteration, so it holds no scheduler
idle), then `r2_balanced`, `r3_per_config_best`,
`r4a_sustained_limit`, `r4b_achievable_limit` and `r5_hardware_limit`, which
are the whole-run per-leaf substitution (`fold::leaf_limits`) folded from the
selected node with the same balanced attribution, so a rung means the same at every
scope, communication leaves included (limited by link rates). Unlocked R3 reads the run's `raw/kernel_grid_peaks.json`;
locked R3 = R2. `r6_segmented_necessary` and `r7_scope_fused_necessary` require
an exact semantic location map plus a reconciling `model.work` label for every
selected worker; a location map lists only non-communication leaves, so
semantic selection skips communication. When they cannot be established they
appear in `omitted_rungs` with the reason. `provenance.communication_leaves`
lists the selected communication leaves, and `provenance.fused_communication_leaves` lists the
selected leaves whose kind's DOC declares `fuses_communication` (a GEMM fused
with an all-gather, a MoE layer that dispatches its own tokens): they stay local
kernels whose limits are never below their network bytes at the one-way
interconnect. Scoped R6/R7 price each `model.work` row at its own
`compute_dtype` peak (the pool's model dtype only for rows from labelers that
predate it), like the whole-run ladder. Unlocked scoped R6/R7 label the
saturated workload (`UNLOCKED_ITERATION_REPLICATION_FACTOR` replicas, weight
reads amortised), as the whole-run unlocked ladder does, so they sit on the same
saturated-batch basis as unlocked R3..R5; locked mode labels the actual batch.

## Cost model notes

- `G_worker` is **read** from `run_meta` (`workers[].gpu_ids.len()`), never inferred
  from tp×dp×ep — the degree→physical-GPU mapping is deployment-defined.
- R0/R1 are exact SQL sums over every row; R2..R5 fold a 1-in-`stride`-iteration
  sample (rates are near-constant across iterations) **anchored to the exact R1**
  by the sampled ratio, so the ladder stays monotone and the buckets stay exact.
- The balanced fold (`cost_tree::Attribution` with `RankFold::Balanced`) re-evaluates each sampled
  row's tree once for R2..R5: rank `Max` → mean/overlap, stream `Parallel` →
  max/overlap (its slowest child for that rung). The same walk attributes each
  rung to the leaves, so per-worker totals and the per-kernel attribution add up.
  On the 555,785-row GLM-5.2 run (834 slots, 1,035 nodes, 11,115 sampled rows) the
  walk takes ~0.3 s of the fold's ~12 s, which is reading the sampled slot lists.
- R3 is not a roofline of the current point. It approximates large-batch
  operation: if any fitted point's algorithmic intensity reaches the GPU-spec
  ridge, the config uses only its peak TFLOP/s; otherwise it uses only peak GB/s.
- `analyze run --lock-batch-size` disables that counterfactual (`R3 = R2`); it
  still loads (or generates) the grid-peaks sidecar for each communication kind's
  best bus bandwidth (its R4a/R4b rate) and each fused kind's network bytes. R5 then classifies every observed leaf separately
  from its current `FLOPs / bytes` versus the GPU ridge point. R6/R7 remain available,
  but they preserve fixed iteration boundaries rather than assuming global rebatching.
- Unlocked output uses `optimality_report.json` and
  `optimality_waterfall.json`; locked output uses the separate
  `optimality_batch_locked_report.json` and
  `optimality_batch_locked_waterfall.json`. A normal analyzer invocation generates
  both whenever optimality is selected; `--lock-batch-size` recomputes only the
  locked variant. Exact iteration requests carry the mode explicitly.
- R4a, R4b and R5 use the active regime: unlocked analysis reuses the R3 grid
  classification; locked analysis uses the current-point classification. R4a is
  `min(R3 leaf, work / sustained rate)`, R4b `min(R4a leaf, work / achievable rate)`
  and R5 `min(R4b leaf, work / spec peak)`.
