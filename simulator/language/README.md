# Unison: models as programs

Unison is the DSL in which every model of the simulator is written, and the compiler behind it. A model's forward is Rust code that calls ops. It is recorded
once; the recording is compiled into the cost of an iteration and into a list of what an engine has to launch.

Design: [L2 op](../../doc/detailed_design/L2.md), [L3 model program](../../doc/detailed_design/L3.md),
[L4 compiled model](../../doc/detailed_design/L4.md). To add a model: `skills/top-add-new-arch/SKILL.md`.

## Files

| Path | Holds |
|---|---|
| `recording/dsl.rs` | Tensors, dimensions, `record`, and the primitives a program may use |
| `recording/batch.rs` | Row-count symbols, predicates, and the `IterationBatch` that gives them values |
| `recording/op_description.rs` | What an op tells the compiler: its kernels, its workspace, its launches |
| `recording/math.rs`, `recording/workspace.rs` | What an op computes, and the temporary memory it needs, for engines |
| `recording/config_constants.rs` | Constants of a config that no price depends on, for the formulas of `recording/math.rs` |
| `recording/query_shard.rs` | The rule that splits prefill queries over a TP group by token |
| `compile/mod.rs`, `compile/blocks.rs` | Recording to cost tree and block DAG; schedule of the streams |
| `compile/listing.rs` | What one iteration launches, for the program or for one rank |
| `compile/report.rs` | Program checks and memory over time |
| `compile/trace.rs` | Perfetto timeline of a training step |
| `compile/export.rs` | Execution IR for `profiling/program_exec` |
| `tests/compiler/` | Small programs through the compiler, written with real ops |

Next to this folder: [`op/`](../op/) has the ops, [`models/`](../models/) the programs, `models/shared/iterwise.rs` the model that puts a
compiled program behind `IterwiseUnifiedModel`, and `arch_selector/programs.rs` the step from a selector to a model.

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
