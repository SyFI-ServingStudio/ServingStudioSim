# Architecture

ServingStudio Sim is a stack of seven layers. Each layer answers one question, uses the layer below it, and hides everything under it.

- **Only L1 produces numbers.** L2 to L4 combine them and hold no simulation state. State begins at L5.
- **A model is code that runs once.** Its forward is recorded when the deployment is built and compiled into a fixed cost structure. An
  iteration only fills in numbers.

## The layers

### L1 — Kernel / Profiling

How long does one kernel take on one GPU?

- **Profiling (Python, `profiling/`)** launches the real kernel on a real GPU and stores a row in `profile.db`, keyed by kernel kind, GPU, backend and
  arguments. `profiling.perf_api` is its only entry point.
- **Timing (Rust, `simulator/engine/src/timing/`)** loads the rows of a kernel once, builds an interpolating cache over them, and answers per-shape queries.
  It also holds the cost tree, which adds slot costs up to one total.

*Sees:* a kernel config, a per-call shape, `profile.db`.
*Doesn't see:* ops, models, parallelism, or the simulation.

### L2 — Op

What does this step of a model launch? An op is a function such as `op::gemm`. Calling it records one step; its description links the step to the L1
kernels that price it.

*Sees:* tensors with per-rank shapes, the GPU name.
*Doesn't see:* the parallel layout, the layer it is in, simulation state.

### L3 — Model program

What does the model run, in what order, on which rank and stream? The forward is a Rust method in the Unison DSL that calls ops. Running it once under
`dsl::record` gives a recording. Tensor-parallel shapes, ranks that run side by side, overlap and batch-dependent branches are all written here.

*Sees:* the model config, the parallel layout, ops.
*Doesn't see:* kernel times, a concrete batch, the KV pool, the clock.

### L4 — Compiled model

What does one iteration cost, and what does it launch? The recording is compiled once into a cost tree, a block DAG, and a listing of kernels, tensors and
memory. The model around it turns a worker's input into the program's batch and declares the KV layout, the weights and the GPU count.

*Sees:* the recording, candidate backends, one iteration's batch.
*Doesn't see:* the KV pool, admission, or the clock.

### L5 — Worker

The first stateful layer. A worker composition is
`<KV, Admission<Selection>, Execution> × Shell(cadence)`. KV owns resource
lifecycle; selection policy is the sole owner of fresh pending membership;
execution turns state into a typed L4 input; the concrete shell owns cadence,
overlap, and completion. Production shells cover whole-iteration, pull+decode,
layer-slot attention, and buffered FFN timelines.

*Sees:* one model contract, its selected components, request state, and local clock.
*Doesn't see:* other workers, or how requests reach it.

### L6 — Orchestrator

Routes a deployment's requests across **pools** of workers. The deployment forms a
hierarchy — deployment → pool → group → worker — and the **pool boundary is L6's
only abstraction**: routing above the pool (L6b, inter-pool) is separate from
routing within a pool (L6a, pool-local). L6 exposes a single object to the layer
above: the `Flow` trait (`on_arrival` / `tick` / `cluster`).

*Sees:* pools of workers, the request stream.
*Doesn't see:* the tick loop, the clock, or trace I/O — it is driven by L7.

### L7 — Sim infrastructure

The deployment-agnostic run machinery: the single-threaded tick loop with one
global clock (`run_sim`), the trace frontend that replays a request arrival trace,
the streaming parquet logging, and the launcher that presents all of this as a run
interface. The **deployment layer** sits at the L6/L7 seam: a `Deployment` trait
plus a `build_flow` dispatch is the one place that turns a preset
into the concrete orchestrator + workers L7 then drives.

*Sees:* a `Flow`, a clock, an arrival trace, the log sink.
*Doesn't see:* what kind of deployment it is driving — that is erased behind `Flow`.

## Module → layer map

Which directory implements which layer. The Rust core is `simulator/src/` and the crates it is built on (`simulator/engine/`, `simulator/models/`); the
Python profiling and the launcher live at the repo top level, and the analyzer is a
standalone crate.

| Directory | Layer | What it holds |
|---|---|---|
| `profiling/` | L1 (Python) | Kernel runners + `profile.db` + the `perf_api` facade; the only source of measured numbers. |
| `simulator/engine/src/timing/`, `simulator/cost-tree/` | L1 (Rust) | Kernel caches, the PyO3 bridge, and the cost tree. |
| `simulator/engine/src/op/` | L2 | Op functions and the kernels behind them; multi-kernel cost math in `op/compound/`. |
| `simulator/models/`, `simulator/engine/src/model/`; `dsl.rs`, `batch.rs` in `simulator/engine/src/unison/` | L3 | The model programs, the recording language, and the batch symbols. |
| `simulator/engine/src/unison/` (the rest) | L4 | Compiler, block DAG, listing, memory, traces, and `deployment.rs`, which maps a selector to a program. |
| `simulator/src/arch_selector/` | L4 | The `arch:` block: selector tags, their parameters, and the inputs they resolve to. For `glm52` and `qwen35`, parameters and inputs are in `simulator/models/<name>/src/archs/<type>.rs`. |
| `simulator/engine/src/contract/` | L4/L5 seam | What a worker asks a model: cost traits, KV cache layout, weight layout. |
| `simulator/src/worker/` | L5 | KV/admission/execution components, concrete cadence shells, build recipes, and per-worker logging. |
| `simulator/src/orchestrator/` | L6 | Deployment → pool → group → worker hierarchy; the `Flow` trait; pool-local vs inter-pool routing. |
| `simulator/src/deployment/` | L6/L7 seam | The `Deployment` trait + `build_flow` dispatch: deployment tag to `Flow`. |
| `simulator/src/sim/` | L7 | `run_sim` tick loop, the trace frontend, the run summary. |
| `simulator/src/log/` | L7 | Streaming parquet writer, the cost-log + manifest sidecar. |
| `simulator/src/schema/` | cross-cutting | The preset/config schema shared across layers. |
| `simulator/engine/src/common/`, `simulator/src/introspect/` | cross-cutting | Shared helpers; the kernel-query / introspection subcommands. |
| `launcher/` (top level) | L7 run interface | Builds the release binary + PyO3 env, prewarms the cache, expands sweeps, validates presets. |
| `gpu/spec.json` (top level) | cross-cutting | Per-GPU peaks, bandwidth, and the alias table every component normalizes GPU names against. |
| `model/` (top level) | outside the stack | HF `config/*.json` (verbatim downloads) plus `work/`, an **independent** necessary-work accountant: theoretical-minimum FLOPs/bytes derived from a model config alone. |
| `analyzer/` (top level) | post-run | Standalone crate (no PyO3): Rust computes analysis subjects, Python renders them. |
| `alignment/` (top level) | validation | Normalizes shared nsys evidence for both simulator validation against real serving and simulator-guided attribution of real-framework changes. |

The last three sit **outside** the seven layers on purpose. `analyzer/` and
`alignment/` read a finished run's artifacts rather than participating in it, and
`model/work/` never reads the simulator's kernel tree — a lower bound derived
from the sim's own decomposition could not detect the sim doing redundant work.

## Build once, evaluate per iteration

At **build** time the program is recorded, every distinct kernel is built through the bridge, and the slots are laid out. Names go into a
`CostManifest` beside the run's logs. At **eval** time, each simulated iteration looks up every slot for its batch and folds the slots into one total.
Nothing is recorded, built or named there; the analyzer rebuilds the breakdown from the manifest after the run.

## What else a recording gives

The recording that prices a model also says what an engine has to launch:

- `python -m launcher export` lists one iteration call by call, for the whole program or for one rank, with the memory it uses and a static address for
  each buffer whose size is known (`launcher/README.md`).
- `python -m alignment.kernel_order` compares that list with an engine capture (`alignment/README.md`).
- `profiling/program_exec` launches the real kernels of a GLM-5.3-Flash program on a GPU, also at those static addresses (`profiling/program_exec/README.md`).

## The cross-language boundary

The only language seam is the PyO3 bridge inside L1, between `simulator/engine/src/timing/`
(Rust) and `profiling/` (Python). Identity is carried by a string that must stay
equal on both sides: a kernel's `KernelSpec::KIND` equals its Python `profile.db`
table name equals its Python facade stem, and the bridge derives the call name as
`get_{kind}_times`. Everything above L1 is pure Rust; everything the profiler
measures is Python. The launcher wires the env so this boundary is invisible at run
time.
