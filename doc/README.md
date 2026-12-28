# ServingStudio Sim

ServingStudio Sim is a discrete-event simulator that predicts the performance of
machine-learning **serving** workloads.
Its defining choice is that timing is **measured, not modelled from first
principles**: the cost of every GPU kernel is profiled once on real hardware into
a cache, and the simulator predicts a whole deployment's throughput and latency by
**composing those measured kernel timings upward** through seven layers.

Two ideas make that fast and honest:

- **Measured timing (L1 is the only source of numbers).** The Rust core never
  guesses how long a kernel takes — it looks the time up in `profile.db`, which was
  filled by launching the real kernel on a real GPU. Every layer above L1 only
  *composes* those numbers; it never invents a new one.
- **A model is a program, recorded once.** You write a model's forward in Rust, in
  the Unison DSL, much as you would in PyTorch. The simulator runs it once to
  record the kernels it launches, compiles the recording into a cost tree, and then
  only evaluates that tree for each iteration's batch.

A **deployment** (unified, prefill/decode-disaggregated, attention/FFN-
disaggregated, pipeline-parallel) is a typed composition of a model, a worker
recipe, and an orchestrator protocol. Its serde tag selects that code path; it is
not a mode flag interpreted throughout the stack.

## The seven layers

Each layer answers one question and hides the layer below it.

| Layer | Name | One-line role |
|---|---|---|
| **L1** | Kernel / Profiling | Measure one kernel on one GPU; serve the time from a cache. The only layer that produces a number. |
| **L2** | Op | A function that records one step of a model and links it to the kernels that price it. |
| **L3** | Model program | The model's forward, written with ops; running it once gives a recording. |
| **L4** | Compiled model | The recording turned into a cost tree, a block DAG and a kernel and memory listing; answers a worker's cost queries. |
| **L5** | Worker | Compose KV, admission/selection, and execution under a concrete cadence shell; own mutable lifecycle and clock state. |
| **L6** | Orchestrator | Route a deployment's requests across pools of workers. |
| **L7** | Sim infrastructure | The deployment-agnostic tick loop, trace frontend, logging, and the launcher. |

L1–L4 are **pure cost queries** without simulation state; L5 is where mutable
state first appears; L6–L7 are routing and run infrastructure.

## How this documentation is organised

- **[architecture.md](architecture.md)** — the layer stack in depth (each layer's
  boundary: what it sees and what it must not) and the **module → layer map** that
  tells you which directory implements which layer.
- **[invariants.md](invariants.md)** — the cross-cutting rules every layer upholds,
  in one place.
- **[architecture_compatibility.md](architecture_compatibility.md)** — the arch
  selectors: which models, precisions and parallel layouts are supported.
- **[detailed_design/](detailed_design/)** — one concise document per layer
  (`L1.md` … `L7.md`): its role, boundary, the directory and key types that
  implement it, and its own invariants.
- **[analyzer.md](analyzer.md)** — the post-run analyzer's design contract (the
  Rust-computes / Python-renders split, the report/payload envelope, the flat
  subject registry, applicability/scope, and the speed budget).
- **[components/](components/)** — one document per cross-layer component that is
  too large to fold into a layer document. Currently
  [`optimal_analyze.md`](components/optimal_analyze.md): the R0–R5 optimality
  ladder, and how the independent necessary-work labeler under `model/work/`
  feeds it.

One companion source sits alongside this folder:

- **Per-module `README.md` files** live next to the code
  (`simulator/src/*/README.md` and `simulator/engine/src/*/README.md`, starting with
  [`unison/`](../simulator/engine/src/unison/README.md) for models; `profiling/`, `launcher/`, `analyzer/`,
  `model/work/`, `alignment/`). They are the finest-grained, code-matching
  reference; when a README disagrees with these docs, the code — and the README
  next to it — wins.

To add a model, follow `skills/top-add-new-arch/SKILL.md`.

## What sits outside the seven layers

Three top-level directories deliberately do not belong to a layer, because each
one has to stay independent of the thing it measures:

- **`analyzer/`** reads a finished run's artifacts, never participates in one.
- **`model/work/`** derives a theoretical-minimum FLOP/byte floor from a model
  `config.json` alone. It never reads the simulator's kernel tree — a bound
  derived from the sim's own decomposition could not detect the sim doing
  redundant work.
- **`alignment/`** provides a shared normalized nsys evidence boundary. One
  direction validates simulator predictions against a real serving profile; the
  other uses simulator predictions to attribute changes in a real framework.
