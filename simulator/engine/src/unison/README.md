# Unison: models as programs

Unison is the DSL in which every model of the simulator is written, and the compiler behind it. A model's forward is Rust code that calls ops. It is recorded
once; the recording is compiled into the cost of an iteration and into a list of what an engine has to launch.

Design: [L2 op](../../../../doc/detailed_design/L2.md), [L3 model program](../../../../doc/detailed_design/L3.md),
[L4 compiled model](../../../../doc/detailed_design/L4.md). To add a model: `skills/top-add-new-arch/SKILL.md`.

## Files

| Path | Holds |
|---|---|
| `dsl.rs` | Tensors, dimensions, `record`, and the primitives a program may use |
| `batch.rs` | Row-count symbols, predicates, and the `IterationBatch` that gives them values |
| [`../op/`](../op/) | One file per op family; `op/mod.rs` exports what a model may call |
| `../op/compound/` | Cost math of the ops that need several kernels |
| [`../../../models/`](../../../models/) | One crate per model family |
| `../model/iterwise.rs` | The model that puts a compiled program behind `IterwiseUnifiedModel` |
| `../model/query_shard.rs` | The rule that splits prefill queries over a TP group by token |
| [`../../../src/unison/deployment.rs`](../../../src/unison/deployment.rs) | Selector tag to model, with the kernel backends of each deployment |
| `compile.rs`, `blocks.rs` | Recording to cost tree and block DAG; schedule of the streams |
| `listing.rs` | What one iteration launches, for the program or for one rank |
| `report.rs` | Program checks and memory over time |
| `trace.rs` | Perfetto timeline of a training step |
| `export.rs` | Execution IR for `profiling/program_exec` |
| `config_constants.rs` | Constants of a config that no price depends on, for the formulas of `../op/math.rs` |

## A model directory

Most families have the same files. Small models keep all of it in one.

| File | Holds |
|---|---|
| `config.rs` | The dimensions the program needs, read from the HF config |
| `model.rs` | The struct and its `#[program("forward")]` |
| `attention.rs`, `moe.rs`, `ffn.rs` | The blocks |
| `batch.rs` | The batch rule: worker input to `IterationBatch` |
| `tests.rs` | Refused inputs, thresholds, KV layout and graph checks |

## Look at a program

```bash
uv run python -m launcher export PRESET --batch CASE            # every call of one iteration
uv run python -m launcher export PRESET --batch CASE --rank 0   # what rank 0 launches
target/release/simulator unison-trace --help                    # training timeline
```

## Tests

```bash
just test-arch-golden llama3    # deployments whose name matches, against their goldens; no filter runs all
```
