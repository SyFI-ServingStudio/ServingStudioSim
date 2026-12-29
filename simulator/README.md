# The simulator

One folder per layer. A layer uses only the folders above it in this table. The folders marked "crate" compile on their own, so a change
rebuilds that crate and what uses it.

| Folder | Layer | Holds | |
|---|---|---|---|
| `common/` | all | Time, ids, requests, GPU specs, parameter schema | crate |
| `kernel/`, `cost-tree/` | L1 | What one kernel costs: profile lookup, interpolation, the cost tree | crates |
| `contract/` | L4/L5 seam | What a worker may ask a model: costs, KV layout, weights | crate |
| `language/` | L3, L4 | `recording/`: what a model's forward is written in. `compile/`: a recording to costs, blocks, memory, listing, execution IR | crate |
| `op/` | L2 | One file per op family: `op::gemm` and the kernels behind it | crate |
| `models/<name>/` | L3 | One family: its layers, its forwards, and `archs/`, one file per `arch.type` of a preset | one crate each |
| `models/shared/` | L3 | What several families really have in common | crate |
| `arch_selector/` | L4 | The preset's `arch:` block to a compiled model | |
| `log/` | L7 | Parquet streams the layers below write to | |
| `ledger/` | L5 | A worker's requests and the KV they hold; the only code that changes either | crate |
| `worker/` | L5 | One worker: scheduling, KV pool, execution | |
| `orchestrator/` | L6 | Pools of workers and routing between them | |
| `deployment/` | L6/L7 seam | The preset's `deployment:` block to an orchestrator | |
| `sim/` | L7 | The clock loop, the request trace, `report/` about a whole run | |
| `commands/` | | Subcommands other than a simulation | |
| `derive/`, `testing/` | | Derive macros; helpers of the model tests | crates |

`op/` comes after `language/` because an op is written in the language: it records a call and tells the compiler its kernels
(`language/recording/op_description.rs`). The compiler never names an op.

Design: [doc/architecture.md](../doc/architecture.md).
