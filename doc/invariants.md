# Invariants

These are the rules the whole stack upholds. They are what keep the layers
composable: as long as each holds, a change inside one layer cannot corrupt the
layer above or below. They are grouped by where they bite.

## Timing and numbers

- **L1 is the only measured layer.** Every number originates from a profiled row in
  `profile.db`. No layer above L1 invents a timing; it only composes L1's outputs.
- **`gpu_name` is explicit in every kernel lookup.** The GPU identity is part of the
  kernel config (taken from the recording), not a per-call input and not an ambient
  global — the cache is keyed per GPU.
- **Coverage OODs up.** A leaf that had to extrapolate, JIT-profile, or missed
  coverage flags itself, and those flags OR their way to the root, so an off-grid
  leaf anywhere is visible at the total.

## CostTree (compile once, evaluate per iteration)

- **INV-1 — the slot count is fixed at compile.** It does not depend on the
  request count. A per-request fan-out (e.g. many prefills) adds up *inside* a
  fixed slot, and a branch the batch does not take keeps its slot at zero.
- **INV-2 — slot index = visit order.** `BuiltOp::eval` pushes metrics in the exact
  order in which `BuiltOp::compile` minted the slots.
- **INV-4 — only Scale and Max touch time.** `flops` / `bytes` / `energy` always
  sum; `time` is only rescaled by a `Scale{n}` fold or overlapped by a `Max` or a
  `Parallel`. A plain `Sum` adds time; nothing else rewrites it.
- **INV-3 — `Scale{n}` folds only identical layers.** Two layers fold when their
  call names, op fold keys, predicates and structure all match. Ranks with uneven
  work are recorded one by one and compared with `Max`.
- **INV-5 — names live only in the manifest.** The hot-path flat tree and the log
  rows carry no names; the `CostManifest` sidecar holds the taxonomy, and render-only
  `Labeled` nodes are dropped from the flat tree.
- **INV-6 — one scalar out, taxonomy replayed.** Runtime aggregation yields a single
  metric per iteration; the analyzer reconstructs the per-call and per-layer breakdown
  from the manifest after the run, not during it.

## Model programs

- **A program is recorded once.** It never sees a concrete batch. Whatever changes
  between iterations is a row-count symbol, a request set, or a `dsl::when`.
- **Tensors have per-rank shapes.** The constructor of a component divides by the
  parallel degree. No op or kernel reads the parallel layout.
- **An op runs its kernels one after another.** Overlap is written in the program,
  with `dsl::start_async` and `dsl::wait`.
- **An op does not choose a backend.** The deployment lists candidates
  (`BackendDefaults`), a preset may override them, and L1 takes the fastest.
- **Engine batching rules live in the batch rule** of the model, not in its program.
- **Gaps are stated.** A launch the program leaves out, or a price borrowed from
  another kernel, is marked where it happens (`dsl::omitted_launch`,
  `Approximation`), and `launcher export` prints it.
- **Models do not depend on each other's choices.** Code is shared only when it
  changes for the same reason; similar blocks of two models stay separate.

## Identity and naming

- **Cross-language identity holds.** `KernelSpec::KIND` (Rust) == `profile.db` table
  name == Python facade stem; the bridge derives `get_{kind}_times` from it. A
  kernel's `ArgsPayload` field set is the wire schema the Python `*Args` dataclass
  validates field-for-field.
- **A slot is named after its call.** The name is `{model}.{call name}`, for example
  `unified.attn_block.o_proj`; an op with several slots adds a suffix. Layers are
  not in the name: the manifest lists the layers each slot prices.

## Deployment, workers, and the run

- **One worker binds one model; many workers to one model (G1).** A worker holds
  exactly one model; several workers may share the same instance.
- **One worker = one physical GPU group (G2).** A worker maps to a single physical
  GPU group; parallelism within that group is the model's concern, not the
  orchestrator's.
- **L5 state has one owner per axis.** KV owns resource accounting; the selection
  policy owns not-yet-started pending membership; execution owns L4 input
  lowering; the concrete shell owns cadence, overlap, and completion.
- **Request-to-KV-partition placement is sticky.** A request does not rotate
  between attention-DP partitions during its KV lifetime; cadence slots are not
  KV partitions.
- **The pool boundary is L6's only abstraction.** Routing distinguishes pool-local
  (L6a) from inter-pool (L6b); the pool is the single unit the orchestrator reasons
  about, and a deployment binds one orchestrator.
- **One sim thread, one global clock.** The simulation runs single-threaded on one
  clock via a single tick loop; there is no concurrent mutation of sim state.
- **`Flow` is the only object L7 holds.** The deployment is erased behind the `Flow`
  trait (`on_arrival` / `tick` / `cluster`) at a single `dyn` dispatch point, so
  the tick loop is deployment-agnostic.
