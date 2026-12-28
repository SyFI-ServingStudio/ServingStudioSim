# Optimality analysis: rung and plot semantics

This document defines the current `optimality` analyzer from the implementation.
It covers the hierarchy from a CostTree kernel location through worker, pool, and
cluster, and explains every stacked-bar section shown by the offline matplotlib
renderer and `viz-ui`.

The implementation is authoritative:

- computation: `analyzer/rust/src/optimality/`;
- offline plots: `analyzer/python/optimality/optimality_plot.py`;
- interactive plots: workspace `ServingStudioUI/app/src/features/metrics/optimality*.ts`.

## 1. What “optimal” means

The analyzer does not claim to find one executable optimal schedule. It constructs
a ladder of increasingly idealized lower bounds for completing the same modeled
work. Removing one constraint at a time makes adjacent rung differences
attributable:

```text
R0 Real
  - idle
R1 Busy
  - imbalance
R2 Balanced
  - batching
R3 Per-config best
  - kernel gap
R4a Sustained limit
  - power gap
R4b Achievable peak
  - hardware gap
R5 Hardware limit
  - excess over necessary work
R6 Segmented necessary
  - fusion opportunity
R7 Scope-fused necessary
```

All rung and bucket values use **GPU·seconds**, not wall-clock seconds:

```text
GPU·seconds = wall time × physical GPU count held by the worker
```

The physical GPU count `G_w` comes from
`run_meta.workers[].gpu_ids.len()`. It is not inferred from `tp`, `dp`, `ep`, or
another parallel degree. If the roster is unavailable, the analyzer degrades to
`G_w = 1` and records a caveat.

The base ladder is monotone after defensive clamping:

```text
R0 ≥ R1 ≥ R2 ≥ R3 ≥ R4a ≥ R4b ≥ R5 ≥ 0
```

R6 and R7 are optional independent bounds. In the intended accounting they obey
`R5 ≥ R6 ≥ R7`, but R6 can exceed sampled R5 when the simulator under-accounts
model work or because the two paths use different sampling. Scope waterfalls
clamp their displayed floors to `0 ≤ R7 ≤ R6 ≤ R5`; kernel ladders retain the raw
difference and report `under_accounted`. A missing GPU spec, grid-peak sidecar, or
necessary-work label does not make the analysis fail; the affected adjacent rungs
collapse and the corresponding bar section becomes zero or the ladder ends at R5.

## 2. CostTree fold used by R2–R5

Each `cost_log` row selects a worker CostTree manifest section. The ordinary tree
fold used for runtime is:

- `Leaf`: the leaf value;
- `Sum`: sum of children;
- `Max`: `max(children) / overlap` — the same section on different ranks;
- `Parallel`: the last stream to end, each side slowed while they overlap —
  concurrent streams on one GPU (`simulator/engine/src/timing/COST_TREE.md`; older logs:
  `max(children) / overlap`);
- `Scale(n)`: `n × child`.

Each rung substitutes its own leaf values and re-evaluates this tree. The fold
changes only `Max`:

```text
Max(children) / overlap  →  mean(children) / overlap
```

The mean is the perfectly balanced load across ranks. A `Parallel` holds
different work sharing one GPU, so there is no load to balance: it keeps
its rule at every rung and is evaluated again with that rung's values.

The fold attributes each row value to its leaves. `Sum` forwards its weight to
every child, `Scale(n)` multiplies it by `n`, `Max` divides it by
`number_of_children × overlap`, and `Parallel` forwards it to the child that ends
last in that rung (an exact tie splits evenly) and, times the share of its time that
it adds by contention, to the other side. Leaf `l`'s contribution
is `c_l(v) = weight_l × v_l` for the chosen leaf values `v`, and

```text
row value = Σ_l c_l(v)
```

In a tree without `Parallel`, `weight_l` is the constant
`∏ 1 / (number_of_children × overlap)` over `Max` ancestors `× ∏ n` over `Scale`
ancestors. Under a `Parallel` it also depends on the children's times in that
row and rung. The same contributions give the worker total and the leaf/location
attribution, so per-location R2–R5 values add back to the scope rung.

R0 and R1 are exact SQL aggregates over all rows. R2–R5 use iterations selected
by:

```text
stride = clamp((max(iter_id) + 1) / 80, 1, 50)
```

For worker `w`, the sampled fold is anchored to exact R1 with:

```text
A_w = exact_busy_ms_w × G_w / sampled_busy_ms_w
Rk_w = A_w × sampled_fold_Rk_w / 1000,  k ∈ {2, 3, 4a, 4b, 5}
```

This anchor includes both the sample upscaling and the worker GPU count. If a
worker has no sampled rows, R2–R5 are set to R1 rather than zero.

## 3. Exact definition of every rung

### Communication leaves are limited by the network

A communication leaf is an ordinary leaf whose resource is the network rather
than the tensor cores or HBM. Its work unit is `bytes_l`, the bytes it moves
per GPU (the cost log records bus bandwidth × time, so a collective's bytes are
already per-GPU wire bytes), and each rung divides them by a link rate:

| Rung | Local leaf rate | Communication leaf rate |
|---|---|---|
| R3 | config's grid TFLOP/s or GB/s | config's grid bus GB/s |
| R4a | sustained GEMM / large copy | the R4b rate (no sustained link rate is measured) |
| R4b | best measured GEMM / large copy | best bus GB/s any grid config of the kind reached on this GPU |
| R5 | spec compute / HBM peak | one-way interconnect: `interconnect_bandwidth_gbps / 2` |

`gpu/spec.json` lists `interconnect_bandwidth_gbps` **bidirectionally** (H200
NVLink: 900), and one GPU's send rate is half of it (450), so R5 uses the
one-way rate. The R4b bus rate is the highest `gbps` among the run's
`raw/kernel_grid_peaks.json` entries of the same kind, so it is the best this
collective reached at any message size and degree the run profiled, capped at
the one-way spec rate. Without a grid peak for that kind, R4a and R4b keep the
leaf's R3 time and its whole gap shows at R5. Batch-locked analysis reads the
same cached sidecar for this rate (its R3 still equals R2).

Communication kinds are the named collectives and point-to-point operations in
`prepare.rs` (`is_communication_kind`, the one list every ladder uses), plus
kinds prefixed by `p2p`, `nccl`, or `comm`. `moe_alltoall` is on that list: it
is the expert-parallel exchange itself, and leaving it out would limit hundreds
of milliseconds of fabric traffic by HBM, as local work. Its sibling
`moe_alltoall_prepare` is deliberately **not** — its time is the local
atomics/index kernels that build the send layout, wrapped around a tiny
metadata exchange. A new comm kind must be added to that list in the same change
that introduces it.

`sparse_mla_shard_q` is on the list too: each call is one Triton kernel that
only stores query or output rows into the peers' symmetric-memory buffers
between two barriers, with no arithmetic of its own.

### Fused communication and compute leaves

A kernel that fuses communication into compute (`fused_ag_gemm`,
`cute_gemm_rs`, `mega_moe`, `mega_moe_relu2_postnorm`,
`rs_sconv_ag_residual_rms_norm`, `moe_ep_quantize_and_all_gather`,
`moe_alltoall_prepare`) stays a **local** leaf; its kind's DOC declares
`fuses_communication`, and the scoped report lists such leaves. A profile row
stores one metric family, so such a row holds only half its work: the fused
GEMM + collective rows are communication rows (bus bandwidth only, no FLOPs),
the mega-MoE rows are compute rows (no network bytes). Each such kind module
therefore defines `work(args) -> KernelWork` (`profiling/db/work.py`), the
missing half derived from the row's arguments:

| Kind | Added from its arguments |
|---|---|
| `fused_ag_gemm` | FLOPs `2·m·n·k`; HBM bytes: gathered activations, weight and output once each |
| `cute_gemm_rs` | FLOPs `2·m·n·k`; HBM bytes: activations, weight and this GPU's output shard |
| `mega_moe`, `mega_moe_relu2_postnorm` | network bytes of the busiest GPU's busier direction: the remote `(ep−1)/ep` share of the MXFP8 rows dispatched to it (and of its own `num_tokens·top_k`) plus the bf16 results combined back |
| `rs_sconv_ag_residual_rms_norm`, `moe_ep_quantize_and_all_gather`, `moe_alltoall_prepare` | HBM bytes of the local read / write (no FLOPs) |

The simulator-facing `get_<kind>_times` facade turns each such row into
`FusedMetrics` (FLOP/s, HBM GB/s and bus GB/s); the stored row is unchanged.
The leaf then logs FLOPs and HBM bytes like any local kernel. Its network
bytes ride through the fitted cache as one ratio per kernel config,
`network_bytes_per_flop` (or `network_bytes_per_byte` for a kind without
FLOPs): `Σ network / Σ FLOPs` over the profiled grid, exported by
`kernel-query peak` into `raw/kernel_grid_peaks.json`. For the fused GEMMs it
is exact (both scale with `m`); for a MoE layer it holds while routed rows
scale with tokens. A sidecar without these fields is regenerated.

Every rung of a fused leaf is its local limit at that rung's rate, never
below its network bytes at the one-way interconnect, and capped by the rung
above:

```text
network_l = FLOPs_l × network_bytes_per_flop + bytes_l × network_bytes_per_byte
t_rung_l  = min(t_above_l, max(local_rung_l, network_l / (interconnect_bandwidth_GB/s / 2)))
```

The link floor uses the spec link at every rung: no sustained or burst link
rate is measured apart from the fused kernel's compute. `kernel-limits`
reports `network_bytes` for these leaves and `bound = network` where the
floor binds at R5.

R6 and R7 count communication as unnecessary work: an ideal single device moves
nothing, so every communication leaf's R5 time sits in `excess_over_necessary`.


### R0 — Real

For worker `w`:

```text
span_w =
  max(wall_start_ms + total_time_ms)
  - min(wall_start_ms)

R0_w = span_w × G_w / 1000
```

This is the GPU capacity held between the worker's first logged start and last
logged completion. The implementation holds the numerator as an intermediate
GPU·ms value and divides by 1000 when publishing GPU·seconds. It includes
scheduler gaps between logged rows.

For an exact selected iteration, there is no separate holding-span boundary.
The analyzer explicitly sets `span = Σ total_time`, so `R0 = R1` and idle is
zero.

### R1 — Busy

For worker `w`:

```text
raw_R1_w = Σ_rows total_time_ms × G_w / 1000
R1_w = min(raw_R1_w, R0_w)
```

It keeps the CostTree row totals exactly as logged but removes time between rows.
The final `min` is the common defensive monotonicity clamp; ordinary
non-overlapping worker rows already satisfy `raw_R1 ≤ R0`. The `R0 - R1`
difference is scheduler idle.

### R2 — Balanced

For each sampled row, use the observed `slot_time_ms` at every leaf and apply the
balanced fold:

```text
sampled_R2_w = Σ_rows Σ_leaves c_l(observed_time_ms)
R2_w = A_w × sampled_R2_w / 1000
```

It preserves observed kernel timings, `Sum`, `Scale`, `Parallel`, and overlap,
while replacing straggler selection inside every `Max` by equal load, so overlap
between streams never reads as imbalance. The `R1 - R2` difference is
critical-path load imbalance. It is not assigned to individual kernels because
there is no unique additive leaf attribution for a `max - mean` critical-path
gap.

#### Routed-expert imbalance inside a fused EP MoE leaf

A fused expert-parallel MoE call (`mega_moe`) is **one** leaf, not a `Max` over
ranks: one kernel synchronizes the EP group, its profiled time is the slowest
rank's (`max` over ranks per launch, median over launches), and the slot
histogram that sets that rank's load is a key of the row. Replacing `Max` by the
mean therefore never sees expert or rank routing imbalance; it sits inside the
leaf's observed time. Before this section the leaf's FLOPs and HBM bytes were
those the profiler counted on its rank 0, which `fold_layerwise_expert_counts`
orders first: the rank with the most non-empty slots, ties broken by rows. That
rank's routed rows lie between the mean and the busiest rank's (a DeepSeek-V4.1
EP4 corpus layer at 1024 tokens per rank: 6300 against a mean of 6144 and a max
of 6464), so part of the imbalance was counted as hardware-necessary work (R5)
and the rest read as kernel gap.

The leaf also reports the same call at a balanced histogram:

- **Simulator.** `op::mega_moe` with `report_routing_imbalance` set (MiniMax-M4 sets
  it, DeepSeek-V4.1 and GLM-5.2 do not) builds a `MegaMoeBalancedReference`
  (`simulator/engine/src/op/compound/mega_moe_balanced.rs`), which also prices the call under forced-balance
  routing (`MegaMoeKernelConfig::with_balanced_routing`: every token's `top_k`
  distinct slots drawn uniformly over the same physical slots, DeepInfer's
  `force_load_balance`), which has the same total routed rows and equal expected
  rows on every slot and rank, from the same kernel cache. When the routed call
  is slower, the leaf reports `LeafMetrics::routing_imbalance_ms = t_routed −
  t_balanced` and logs the balanced call's FLOPs and bytes; its time and energy
  stay the routed call's. A skewed router that touches fewer experts can make
  the call faster than balanced; that leaf reports nothing. A forced-balance run
  builds no reference. The value rides in the
  `cost_log` column `slot_routing_imbalance_ms` (slot-aligned, null for a row in
  which every slot is 0).
- **What it covers.** The reference is uniform over every physical slot, not
  only balanced over ranks, so `imbalance_routing` is cross-rank imbalance
  (the busiest rank's rows above the mean) **plus** within-rank expert skew
  (a rank's hot experts' extra M blocks against an even spread over its own
  slots). At EP1 there is no cross-rank part: the whole value is within-rank
  expert skew.
- **Analyzer.** Every rung from R2 down takes the leaf at its balanced time,
  `slot_time_ms − slot_routing_imbalance_ms`, with the balanced work, so
  batching, kernel, power and hardware gaps are those of the balanced call. The
  rows that carry a value are folded once more at observed times; the difference
  is the routing share of `R1 − R2`:

  ```text
  imbalance_routing_w = A_w × (Σ_rows fold(observed) − Σ_rows fold(balanced R2)) / 1000
  imbalance           = R1 − R2 = rank-Max imbalance + imbalance_routing
  imbalance_routing   = cross-rank imbalance + within-rank expert skew (fused EP MoE leaves)
  ```

  The waterfall keeps one `imbalance` bucket (its buckets still sum to R0);
  each level carries `imbalance_routing` beside it when non-zero, and each
  `kernels[]` entry its additive share as `routing_imbalance` (observed minus
  balanced contribution, so the shares add to the scope value). Such an entry's
  `real` is the balanced reference; `observed_gpu_s = real + routing_imbalance`
  is the time the leaf was priced at. Scoped and
  `kernel-limits` reports take the same balanced leaf time.

The reference is a seeded draw, so at small token counts its own histogram is
not perfectly flat; that residual stays inside the balanced time and
understates the routing share. Even a `routing: uniform` run with EPLB slots
reports a small share: its replicas sit on whichever experts the uniform history
favoured. Applying this to another fused EP MoE kind
(`mega_moe_relu2_postnorm`) means building a `MegaMoeBalancedReference` in its op;
for another model, setting `report_routing_imbalance`. Both need profiling of the forced-balance
rows of its configs.

### R3 — Per-config best

R3 asks what the same fixed structural kernel configuration could cost at its
best profiled rate over the batch/free axis.

In **batch-unlocked** mode, the analyzer queries one grid ceiling for each unique
`(kind, kernel_config)`. It chooses exactly one rate basis:

- compute basis if any fitted grid point reaches the GPU ridge point;
- bandwidth basis otherwise;
- communication leaves use the bandwidth basis (their grid bus GB/s).

For a compute-classified leaf:

```text
t3_l = min(observed_time_l, FLOPs_l / grid_peak_TFLOP/s)
```

For a bandwidth-classified leaf:

```text
t3_l = min(observed_time_l, bytes_l / grid_peak_GB/s)
```

The units are converted to milliseconds in code before folding. The `min` ensures
that an incomplete or noisy ceiling never makes a lower-bound rung slower than
the observed leaf.

In **batch-locked** mode, the large-batch counterfactual is disabled:

```text
t3_l = observed_time_l
R3 = R2
```

Therefore the batching section is exactly zero in batch-locked output.

If the grid-peak sidecar cannot be loaded or generated, the affected leaf falls
back to its observed time, also making its R3 contribution equal to R2.

### R4a — Sustained limit

R4a asks what the leaf would cost if it ran at the rate a real kernel of the
same kind of work **holds** on this GPU when the GPU stays busy. That rate is
lower than the best profiled row (R4b) on a power-limited GPU: the profiler
flushes L2 and pays host dispatch between launches, so a short kernel runs on a
partly idle board and keeps clocks that back-to-back work cannot hold under the
board power limit. On a 1000 W B200 the best NVFP4 GEMM row reads 6.66 PF/s at
1965 MHz; the same GEMM replayed back to back from a CUDA graph settles at
5.19 PF/s at about 1425 MHz, with the software power cap as the throttle reason.

The rates are the entry's `sustained` block in `gpu/spec.json`:

```json
"sustained": {"tflops": {"bf16": 1440, "fp8_e4m3": 2778, "mxfp8_e4m3": 2495,
                         "nvfp4_e2m1": 5186},
              "copy_gbps": 6986}
```

`gpu/measure_sustained.py` measures them on an idle GPU of that model. The
fastest row is the wrong kernel to replay: a short GEMM reads fast because it
ran at boost clocks between flushes, not because it uses its cycles well. On
the B200 the fastest FP8 row (2048×16384×5120, 3.52 PF/s) holds 2.68 PF/s back
to back, while a larger 8192×16384×5120 GEMM of the same backend holds
2.78 PF/s. So for each dtype the script measures a few candidate rows — per
backend the fastest row, the fastest row lasting at least 1 ms (the power
limiter acts within about a millisecond, so such a row already reads near its
sustained rate), and the row with the most FLOPs — and keeps the highest
sustained rate. The copy applies the same rule to `elementwise` copy rows of at
least 1 GiB. Each candidate runs through
`python -m profiling measure --cuda-graph --no-clear-l2` for 10 s, and its rate
over the window's last second is its sustained rate; the script records every
candidate and the winning backend and shape in its `sustained.json` artifact. A class
takes its best dtype string. Each rate is capped at the R4b rate of the same class, so R4a ≥ R4b.
Communication leaves use their R4b link rate.

```text
tA_l = min(t3_l, FLOPs_l / sustained_TFLOP/s(dtype class))   compute-classified
tA_l = min(t3_l, bytes_l / sustained_copy_GB/s)              bandwidth-classified
tA_l = min(t3_l, bytes_l / best_bus_GB/s(kind))              communication
```

The `R3 - R4a` difference is the **kernel gap**: how far the modeled kernels are
from what the best GEMM or copy sustains on the same GPU. It is attainable by a
real kernel in principle, though a non-GEMM operation need not reach a GEMM's
rate. A kernel that was profiled faster than the sustained rate (a short
kernel at boost clocks) has no kernel gap; its distance to R4b is power gap.
Without a `sustained` block, or for a dtype class it does not cover, R4a uses
the R4b rate: the power gap is zero and the kernel gap is measured against R4b.

### R4b — Achievable peak

R4b uses the best rate any measured kernel reaches for the same kind of work
on this GPU, rather than the spec sheet. It uses two measured ceilings from
`profile.db`, read by `profiling/db/achievable.py` and cached as
`raw/achievable_peaks.json`:

- **compute:** the highest `single_gemm` TFLOP/s of the leaf's dtype class over
  every backend and shape. The class groups dtype strings by tensor-core
  precision (`fp8_e4m3` and `mxfp8_e4m3` are both fp8), with the same
  classifier R5 uses.
- **bandwidth:** the highest `elementwise` copy (`input_size_bytes ==
  output_size_bytes`) GB/s among rows with at least 1 GiB of input. Smaller
  copies overstate HBM bandwidth even though the profiler cold-flushes L2 first:
  L2 is write-back, so a copy whose output fits in L2 finishes before its writes
  reach HBM (a B200 copy of 80 MB reads 8.4 TB/s against an 8 TB/s HBM). At
  1 GiB, at least 8× the L2 of every catalogued GPU, the absorbed writes are a
  few percent of the traffic.

Outlier rows are excluded, and each rate is capped at the matching spec peak
so R4b never falls below R5. R4a, R4b and R5 use the same compute-versus-bandwidth
classification.

```text
tB_l = min(tA_l, FLOPs_l / best_gemm_TFLOP/s(dtype class))   compute-classified
tB_l = min(tA_l, bytes_l / best_large_copy_GB/s)             bandwidth-classified
tB_l = min(tA_l, bytes_l / best_bus_GB/s(kind))              communication
```

The `R4a - R4b` difference is the **power gap**: what the same work would save
if the GPU held the clocks of a short profiled kernel. It is a property of the
board's power limit, not of the kernel. If `profile.db`, the run's GPU, or the
dtype class has no qualifying rows, the affected leaf keeps its R4a value.

### R5 — Hardware limit

R5 replaces the achievable peak with the matching dense compute peak or HBM
bandwidth from `gpu/spec.json`. Communication leaves use the one-way
interconnect bandwidth.

In batch-unlocked mode, R4a, R4b and R5 reuse the compute-versus-bandwidth classification
chosen for R3. In batch-locked mode, it classifies every observed leaf from its
current arithmetic intensity relative to the hardware ridge point.

For a compute-classified non-communication leaf:

```text
t5_l = min(tB_l, FLOPs_l / dtype_hardware_peak_TFLOP/s)
```

For a bandwidth-classified non-communication leaf:

```text
t5_l = min(tB_l, bytes_l / hardware_HBM_GB/s)
```

For a communication leaf:

```text
t5_l = min(tB_l, bytes_l / (interconnect_bandwidth_GB/s / 2))
```

A fused communication + compute leaf takes the larger of its local R5 and its
network bytes at the one-way interconnect (see "Fused communication and compute
leaves").

The compute peak is the dtype of the kind's `#[compute_dtype]` field, except
that a mixed-precision MMA runs at its wider operand's rate: when the config
also names a wider `activation_dtype` (DeepGEMM's mega MoE: MXFP8 activations
on MXFP4 weights, `kind::mxf8f6f4`), the peak is the FP8 one, not FP4.

The dtype peak is selected from the leaf config (`dtype`, `q_dtype`,
`input_dtype`, then `kv_dtype`; default `bf16`). Because the achievable rates
are capped at the spec peaks, R5 equals what it would be computed directly from
R4a. The `R4b - R5` difference is the **hardware gap**: the best measured kernel
versus the spec sheet under that selected regime. No measured kernel closes it,
so it is not a prediction that the spec peak is attainable.

If the GPU spec or required dtype peak is absent, the affected leaf uses its R4b
upper bound, so R5 collapses onto R4b and hardware gap is zero.

### R6 — Segmented necessary work

R6 is independent of CostTree `slot_flops` and `slot_bytes`, except for
routed-expert calls (below). Rust reconstructs the workload from logged
workload groups, and `model.work` computes the minimum semantic FLOPs and bytes
for the model.

For semantic segment `s` inside one allowed composition boundary:

```text
C_s = min_FLOPs_s / hardware_peak_FLOP/s(dtype_s)
M_s = min_bytes_s / hardware_HBM_byte/s
N_s = max(C_s, M_s)

R6_boundary = Σ_s N_s
```

`dtype_s` is **per segment**, reported by the labeler on the wire, not one dtype
for the whole pool. A checkpoint is mixed: an FP8 MoE still keeps its router,
its norms, and (for GLM-5.2 DSA) its BF16 FlashMLA kernel off the FP8 tensor
cores. The labeler resolves each segment's precision from the model config's own
`quantization_config` — matched per weight matrix against `modules_to_not_convert`
— and from mechanism facts that are independent of the checkpoint. Note this is a
different question from R5's `dtype`, which comes from the *measured leaf's*
config in the manifest; R6 asks what the minimum work would run at, not what the
run happened to launch.

Thus R6 keeps semantic operations segmented and pays a separate roofline for each
one. It removes work present in the simulator/kernel accounting but absent from
the model's minimum semantic work, such as repeated weight traffic or avoidable
activation traffic. Batch-unlocked analysis applies this to the aggregated scope
workload. Batch-locked analysis evaluates each fixed iteration shape first, applies
its occurrence count, and then sums those boundary results.

**Routed experts.** Which experts a step reads is the router's choice, a run
fact the model cannot supply, and nothing inside a routed-expert call is
unnecessary. `model.work` therefore keeps a routed-expert row (`Segment.routed`)
in the label with zero work, and every leaf whose kind DOC declares
`KernelDoc.routed_experts` keeps its own R5 contribution as necessary work, in
the same mode and amortization as R5 (locked: the logged slot FLOPs/bytes at
the current point; unlocked: the R3 regime's bound at the spec peak). Every EP
rank's leaf contributes its own work. For a kind that fuses dispatch/combine
into the call (`mega_moe*`) only the local part counts; its network floor stays
communication. The routed work adds unchanged to the location, to R6 and to R7
at every scope (run levels, exact iteration, scoped selection), split by the
resource its leaf divides by so unlocked parents can still recompute
`max(compute, memory)`. If the kind vocabulary cannot be read, R6/R7 are
withheld rather than read routed work as zero.

For a kernel ladder, a versioned semantic-location map must cover every
non-communication manifest location and consume every semantic segment exactly
once. Only then is `N_s` attached to locations. Communication locations receive
zero necessary work: an ideal single device moves nothing, so their whole R5
time is excess. Attribution is all-or-nothing; a partial mapping does
not silently turn missing work into zero.

### R7 — Scope-fused necessary work

R7 adds the semantic work before applying one roofline inside the allowed
composition boundary:

```text
R7_boundary = max(
  Σ_s min_FLOPs_s / hardware_peak_FLOP/s(dtype_s),
  Σ_s min_bytes_s / hardware_HBM_byte/s
)
```

It is the lowest and most permissive bound: compute-bound semantic work may
offset memory-bound semantic work as if the boundary were fully fused or
overlapped. The compute term still sums *per segment* rather than dividing one
global FLOP total by one peak — fusing every leaf into a single kernel does not
fuse precisions. In batch-unlocked mode the boundary can be the worker, pool, or
cluster workload. In batch-locked mode the boundary remains each fixed iteration,
and the scope R7 is the occurrence-weighted sum of those per-iteration results.
The `R6 - R7` difference is fusion/overlap opportunity within that policy.

R7 is aggregate-only. It has no honest per-kernel decomposition, so the kernel
ladder draws it as one global segment rather than inventing leaf shares.

## 4. Plain-language rung definitions

All values below are GPU·seconds.

- **R0 — Real:** `(last iteration finish time − first iteration start time) × physical GPU count`.
- **R1 — Busy:** `sum of all logged iteration durations × physical GPU count`.
- **R2 — Balanced:** R1 after replacing each parallel group's slowest branch with its average branch time.
- **R3 — Per-config best:** R2 with every fixed kernel configuration run at its best measured grid rate.
- **R4a — Sustained limit:** R3 with compute work run at the best rate a GEMM of the same precision holds back to back, and memory work at the best rate a large copy holds back to back.
- **R4b — Achievable peak:** R4a with compute work run at the fastest measured GEMM of the same precision, memory work at the fastest measured large copy, and each collective at the best bus bandwidth its kind reached.
- **R5 — Hardware limit:** R4b with compute, memory and network work run at the GPU's theoretical hardware limits (the one-way interconnect for the network).
- **R6 — Segmented necessary:** the minimum semantic compute and memory work, with each semantic segment paying its own roofline cost.
- **R7 — Scope-fused necessary:** the same minimum semantic work, with all segments in the allowed scope fully fused or overlapped before one roofline cost is paid.

## 5. Meaning at each hierarchy level

### Kernel location

A “kernel” row is a manifest **location name**, not necessarily one unique
runtime launch or one kernel kind. Equal location names are interned across
sections/workers; `Max` siblings and DP replicas of that location pool together.

The additive kernel baseline starts at R2:

```text
kernel R2 = anchored Σ c_l(observed_time)
kernel R3 = anchored Σ c_l(per_config_best)
kernel R4a = anchored Σ c_l(sustained_limit)
kernel R4b = anchored Σ c_l(achievable_limit)
kernel R5 = anchored Σ c_l(hardware_limit)
```

There is no per-kernel R0 or R1. Idle and imbalance are scope-level critical-path
effects. If necessary-work mapping succeeds, a location also has R6; R7 remains
aggregate-only.

The legacy payload field `kernels[].real` means **balanced R2**, not R0 Real.

### Worker

A worker owns the base computation:

- R0 and R1 are exact worker SQL aggregates multiplied by `G_w`;
- R2–R5 are sampled balanced folds anchored to exact worker R1;
- R6/R7 come from the worker workload label when available.

The complete worker kernel ladder reconciles as:

```text
Σ_kernel R2 = worker R2
Σ_kernel R3 = worker R3
Σ_kernel R4a = worker R4a
Σ_kernel R4b = worker R4b
Σ_kernel R5 = worker R5

worker R1 = Σ_kernel R2 + aggregate imbalance
worker R0 = worker R1 + aggregate idle
```

### Pool

For every base rung:

```text
Rk_pool = Σ_workers_in_pool Rk_worker,  k ∈ {0, 1, 2, 3, 4a, 4b, 5}
```

Pool idle and imbalance are therefore sums of worker gaps, not a newly measured
pool wall-span or a second cross-worker critical-path fold.

For R6/R7, aggregation follows the selected batch policy described below. The
analyzer emits a complete pool ladder; the UI selects it and does not reconstruct
it from worker JSON.

### Cluster

For every base rung:

```text
Rk_cluster = Σ_all_workers Rk_worker,  k ∈ {0, 1, 2, 3, 4a, 4b, 5}
```

As at pool level, cluster R0 is the sum of worker-held GPU capacity, not
`cluster wall span × total cluster GPUs`. This is important when pools have
different active windows.

R6/R7 again follow the batch policy. The analyzer emits the complete cluster
ladder and validates that every additive location rung reconciles with its scope
total.

### Iteration

Iteration is a detail scope rather than another roll-up tier. An exact selected
`(pool, worker, iter_id)` folds every matching row, without stride sampling, and
sets R0=R1. The run payload also carries a synthetic `iteration` level made from
cluster rungs with idle forced to zero; the offline overview intentionally omits
that synthetic row because it is Busy-anchored while the other bars are
Real-anchored.

## 6. Batch-unlocked versus batch-locked necessary work

The mode changes two independent counterfactuals.

| Concern | Batch unlocked | Batch locked |
|---|---|---|
| R3 batching | Best fitted grid rate for the fixed config | Disabled: R3=R2 |
| R5 regime | Reuses R3's large-grid compute/bandwidth class | Classifies each current leaf |
| Public worker/pool/cluster floors | Add workload totals at that scope, then evaluate scope rooflines | Evaluate each distinct observed fixed-batch shape, multiply by occurrences, then add |
| Kernel-ladder worker attribution | Label a 10,000× replicated workload, then normalize; this amortizes weights without changing sequence geometry | Preserve each fixed-iteration boundary |
| Parent R6/R7 | Add FLOPs/bytes and reevaluate rooflines at the wider scope | Add child rooflines already evaluated at fixed-batch boundaries |

The locked policy prevents a compute-bound iteration from canceling a
memory-bound iteration. The unlocked policy deliberately permits that
counterfactual at wider scopes.

## 7. What every plot and bar section means

All stacked charts are drawn left-to-right from the lowest available floor.
Recoverable headroom accumulates to the right until the full bar reaches its
baseline total.

### Scope optimality waterfall

This is the cluster/pool/worker view. `viz-ui` shows the selected scope followed
by its immediate children:

- cluster view: cluster, then each pool;
- pool view: pool, then its workers;
- worker view: the selected worker;
- exact iteration view: one on-demand iteration row.

Without R6/R7, the left-to-right sections are:

| Bar section | Exact value | Meaning |
|---|---:|---|
| `hardware_optimal` | R5 | Hardware-roofline work remaining after all modeled headroom above it |
| `hardware_gap` | R4b−R5 | Best measured GEMM / large copy versus spec-sheet compute/HBM peak |
| `power_gap` | R4a−R4b | Sustained back-to-back rate versus the best measured (boost-clock) rate |
| `kernel_gap` | R3−R4a | Profiled kernel versus the sustained GEMM / large copy (a collective: versus its kind's best bus bandwidth) |
| `batching` | R2−R3 | Loss relative to the best fitted rate for the fixed config |
| `imbalance` | R1−R2 | Rank `Max` critical path versus balanced mean |
| `idle` | R0−R1 | Gaps between worker rows inside its held span |

When R6/R7 are available, the displayed, R5-clamped floors replace the R5
section:

| Bar section | Exact value | Meaning |
|---|---:|---|
| `hardware_necessary` on the Rust wire / `scopeFusedNecessary` in `viz-ui` | R7 | Irreducible scope-fused semantic work |
| `fusion` | R6−R7 | Benefit available from fusing/overlapping semantic segments |
| `excess_over_necessary` | R5−R6 | Simulator/kernel work beyond minimum segmented semantic work |

The replacement is telescoping after that display clamp:

```text
R5 = (R5 - displayed_R6) + (displayed_R6 - displayed_R7) + displayed_R7
```

Therefore every scope bar still sums to R0. Exact iteration bars sum to R1
because their idle section is zero by construction.

`optimality_ratio` is `R5 / bar_total`. `necessary_ratio`, when available, is
`R7 / bar_total`. Neither ratio means “fraction of wall time spent executing
useful kernels”; both are lower-bound GPU-work ratios.

The offline files are:

- `optimality_waterfall.png`: absolute GPU·seconds;
- `optimality_waterfall_normalized.png`: every bar independently scaled so its
  own Real is 100%.

The offline overview includes cluster, pool, and worker rows but omits the
synthetic iteration row.

### Per-kernel optimality bars

Each bar's total is the location's **R2 Balanced**, not R0 Real. This is why
there are no idle or imbalance sections.

Without mapped necessary work:

```text
R2 = (R2-R3) + (R3-R4a) + (R4a-R4b) + (R4b-R5) + R5
```

The sections are batching, kernel gap, power gap, hardware gap, and
hardware optimal, with R5 drawn at the left.

With mapped necessary work, `viz-ui` splits R5 per location:

| Bar section | Value |
|---|---:|
| `necessaryCovered` | `min(R5_location, R6_location)` |
| `redundant` | `max(R5_location - R6_location, 0)` |
| `hardwareGap` | `max(R4b_location - R5_location, 0)` |
| `powerGap` | `max(R4a_location - R4b_location, 0)` |
| `kernelGap` | `max(R3_location - R4a_location, 0)` |
| `batching` | `max(R2_location - R3_location, 0)` |

If the independent R6 location floor exceeds R5 by more than 0.5% of R6, the
stack cannot include the excess without becoming longer than R2. `viz-ui` keeps
the stack telescoping through R5 and draws a red diamond at R6 to mark
`under_accounted` work. Smaller positive differences are retained in payload
diagnostics but treated as sampling-scale noise.

The interactive view shows at most 16 named locations and sums lower-ranked
locations into `other`. It can toggle:

- **Real scale**: absolute GPU·seconds;
- **Normalized**: each kernel's own R2 is 100%.

The offline `optimality_kernels*.png` files use the run-wide legacy top-16
location array and currently show only the R2–R5 five-section form, even when
mapped R6 data exists elsewhere in the payload.

### Kernel rung ladder

The ladder uses one horizontal stacked bar per rung. A kernel location keeps the
same categorical color across rungs, so its shrinking contribution can be
followed vertically.

For the complete-scope view:

- R0 uses all R2 kernel pieces, then appends aggregate imbalance and idle;
- R1 uses all R2 kernel pieces, then appends aggregate imbalance;
- R2 uses the attributable balanced kernel pieces;
- R3 uses each kernel's per-config-best value;
- R4a uses each kernel's sustained-limit value;
- R4b uses each kernel's achievable-peak value;
- R5 uses each kernel's hardware-limit value;
- R6, when present, uses each location's mapped necessary work;
- R7, when present, is one aggregate globally fused segment.

R0 and R1 deliberately reuse the R2 kernel baseline. Their colored kernel
pieces must not be read as per-kernel R0/R1 attribution; the only exact statement
is that the appended aggregate chunks reconcile the totals.

When `viz-ui` filters the ladder to one selected kernel, it omits aggregate idle
and imbalance. The displayed R0 and R1 rows then equal that kernel's R2 merely to
keep the same rung layout; they are not standalone Real/Busy measurements for the
kernel.

`viz-ui` renders analyzer-owned worker, pool, cluster, and exact-iteration ladders
through R7 when available. The offline matplotlib
`optimality_workers/<worker>_kernel_ladder.png` currently renders worker ladders
only through R5 and adds translucent ribbons between non-zero contributions.

## 8. Reconciliation identities

These identities are the quickest way to interpret or audit a payload:

```text
R0 = R1 + idle
R1 = R2 + imbalance
R2 = R3 + batching
R3 = R4a + kernel_gap
R4a = R4b + power_gap
R4b = R5 + hardware_gap
R5 = displayed_R6 + excess_over_necessary
displayed_R6 = displayed_R7 + fusion   (in the scope waterfall)
```

At worker, pool, and cluster scope:

```text
Σ_kernel R2..R5 = scope R2..R5
Σ_kernel raw_R6 = scope raw_R6          (when strict attribution exists)
```

R7 is intentionally excluded from the second identity because it is
scope-fused and aggregate-only.

## 9. Degraded cases that change interpretation

- Missing `run_meta` GPU roster: values use `G=1` for affected workers and are
  not physical GPU·seconds.
- Missing grid peaks in unlocked mode: R3 collapses toward R2; batching headroom
  is understated.
- Batch-locked mode: R3=R2 by definition; zero batching is policy, not evidence
  that the observed batches are large.
- No `sustained` block in `gpu/spec.json` for the GPU (`meta.sustained_rates_available`
  false) or dtype class: R4a collapses onto R4b; power gap is zero and
  kernel gap absorbs it.
- Missing `profile.db` rows for the GPU or dtype class: R4b collapses toward R4a
  (`meta.achievable_peaks.source`).
- Missing GPU spec or dtype peak: R5 collapses toward R4b; hardware gap is
  understated or zero. A spec without `interconnect_bandwidth_gbps` leaves
  communication leaves at R4b.
- No grid peak for a communication kind: its R4a and R4b keep the R3 time, and
  its whole link headroom shows as hardware gap.
- Missing `model.work` label: the bar ends at R5 and uses
  `hardware_optimal`; this does not prove all R5 work is semantically necessary.
- Missing or non-reconciling semantic-location map: scope waterfall floors may
  still exist, but the kernel ladder cannot show per-location R6.
- Partial worker necessary-work coverage: the parent kernel ladder remains
  R0–R5 rather than treating missing children as zero.

Always read `meta.caveats`, `meta.peaks_source`, `meta.gpu_spec_matched`, and the
necessary-work availability fields before comparing plots across runs.
