---
name: impl-compose-arch
description: >-
  Write the program of a model under simulator/models/ from existing ops:
  its blocks, partition, batch rule, backends, and KV layout. Not for writing an op
  (impl-compose-op) or making the model selectable (impl-wire-new-arch).
---

# Compose a Model Program

A program is Rust code that calls ops in the order the engine launches them. It runs
once, when the model is built. The recording is compiled into a cost tree, and each
iteration is priced by evaluating that tree on the batch.

Read `doc/detailed_design/L3.md` for the program, `doc/detailed_design/L4.md` for
what it compiles to, and `simulator/engine/src/unison/README.md` for the files.

You need the decision table from `top-split-model-into-kernels`, and an op for every
row of it.

## 1. Start from the closest model

| Your model | Read |
|---|---|
| Dense, tensor parallel | `simulator/models/llama3/src/dense_tp.rs`, `simulator/engine/src/model/gqa_blocks.rs` |
| Attention data parallel | `simulator/models/llama3/src/dense.rs` |
| MoE with expert parallelism | `simulator/models/qwen3_moe/` |
| Pipeline parallel | `simulator/engine/src/model/pipeline.rs`, `simulator/models/glm52/src/programs/pipeline/` |
| Speculative decoding | `simulator/models/ergo/` |

Each model family is a crate, `simulator/models/<name>/`. Small models use `src/lib.rs` and
`src/config.rs`; larger ones the files listed in the README. Copy the `Cargo.toml` of another
model, add `model-<name>` to the root `Cargo.toml` and `pub use model_<name> as <name>;` to
`simulator/src/model/mod.rs`.

Write the blocks of your model in its own crate, even if another model has similar
ones. A model never depends on another model's crate; `simulator/src/model/coupling_tests.rs`
checks this. The modules every model may use are in `simulator/engine/src/model/`.

## 2. Config

Read the dimensions from the Hugging Face config in a `ModelCfg::from_json`
(`simulator/models/llama3/src/config.rs` is the example). Hard-code no dimension. Put the deployment
settings in a separate `*Parallel` struct.

Name each dimension: `Dim::param("hidden", 4096)`. Arithmetic on a `Dim` keeps the
formula, so a config in the cost tree can say `intermediate / tp`.

## 3. Weights and partition

Create weights with `dsl::parameter(name, shape, dtype)` when the block is
constructed. The shape is one rank's part, so the partition is written once, there:

```rust
let tp = Dim::param("tp", parallel.tp_size);
let shard = intermediate / tp;   // assert first that it divides evenly
```

- Assert that every split divides evenly, and name the dimension.
- Tensor parallelism splits heads and intermediate widths. It does not split
  `hidden`: an all-reduce sends the full `[tokens, hidden]`.
- Tensor parallelism of 1 is the same code. `op::all_reduce` handles a group of
  one rank.

Use `dsl::request_state` for the KV cache and other state kept between iterations.

## 4. The forward

```rust
#[program("forward")]
fn forward(&self) {
    let tokens = dsl::input_port(..);
    let mut hidden = op::embedding("embedding", tokens, self.embedding);
    for (index, layer) in self.layers.iter().enumerate() {
        hidden = dsl::in_layer(index, || layer.forward(hidden));
    }
    // final norm, last token of each request, lm_head
    dsl::output_port("logits", vec![logits]);
}
```

Record every launch in the order the engine issues it. Layers wrapped in
`dsl::in_layer` that cost the same are priced once and multiplied; write the loop
over all layers and do not fold by hand.

Tensors have a row count that the batch decides (`RowCountSource`), such as
`Tokens` or `Requests`. `dsl::view_with_rows` selects rows, as for the last token of
each request before `lm_head`.

### Choosing between paths

| The path depends on | Use |
|---|---|
| The batch | `dsl::when(&BatchPredicate::.., \|\| ..)`. When it does not hold, the slots stay and cost zero. |
| The batch, and later calls read either result | `dsl::if_else(&predicate, name, \|\| a, \|\| b)` returns the side the batch takes. Several tensors go in a struct that derives `Stash`: its field names are the names in the export |
| The deployment | `dsl::variant(segment, chosen, [(choice, &closure), ..])` |

### Several ranks

All ranks run the same launches with the same rows: write one rank. This is the
normal case for tensor parallelism.

Ranks differ in rows: `dsl::per_rank(n, |rank| ..)`, or
`dsl::per_rank_with_local_batch` when each rank has requests of its own, as with
attention data parallelism. The region costs as much as its slowest rank. The
difference between the ranks is load imbalance, so do not use this for overlap.

After the region, `dsl::own_rank` continues with each rank's own output.
`dsl::one_rank_for_all` continues with one rank's output and needs an
`Approximation`.

### Overlap

```rust
let (done, shared) = dsl::start_async(STREAM, || shared_experts.forward(x));
let routed = experts.forward(x);
dsl::wait(done);
```

Use it only where the engine runs two CUDA streams at once. Put `wait` where the
engine joins them. Find the streams and the join in the framework source and in the
capture before choosing between calls in sequence, `per_rank`, and `start_async`.

### What you leave out

Never drop a launch silently.

| Case | Write |
|---|---|
| A launch with no price | `dsl::omitted_launch(name, reads, reason)` |
| The price is an estimate | `dsl::approximate_last_call(Approximation::PriceOnly(reason))` |
| The recorded data flow is not the real one | `Approximation::Undefined(reason)` |

`launcher export` prints these.

## 5. Batch rule

The batch rule turns the worker's `UnifiedArchInput` into an `IterationBatch`, which
gives every row count a value. `one_batch_per_group` and `single_group` in
`simulator/engine/src/model/iterwise.rs` cover the plain cases. Return an error for an input the
deployment cannot run, never a wrong price. Do not refuse a batch the engine would
run.

A row count of your own is `RowCountSource::Named`. Set it in the batch rule with
`with_row_count` and declare it in the program with `dsl::provide_row_counts`. The
build fails on an undeclared one.

## 6. Backends

`backend_defaults()` returns the kernels this deployment uses:

```rust
BackendDefaults::new()
    .kind::<RmsNormSpec>(&["flashinfer"])
    .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch", "torch_linear"])
    .call("lm_head", &["torch"])
```

`call` wins over `kind_with_dtype`, which wins over `kind`. Several names mean the
fastest one is taken. A kernel with no entry, and a `call` name that matches no call,
fail the build. Take the names from the capture.

## 7. Build

`build` records the program, compiles it, and wraps it. See
`simulator/models/llama3/src/dense_tp.rs::build`:

1. `dsl::record(gpu_name, || Model::new(..).forward())`
2. `CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AdjacentIdentical, &backend_defaults(), bridge)`
3. Return `UnisonIterwiseModel { .. }`.

`UnisonIterwiseModel` (`simulator/engine/src/model/iterwise.rs`) serves any model with one program and one
batch per iteration. When that is not enough, for example with a draft model or
an attention-only side, write a type of your own that implements the trait its worker
needs (`simulator/engine/src/contract/mod.rs`; L4 lists the traits).

`LayerFolding::AllIdentical` also merges identical layers that are not next to each
other.

## 8. KV cache and weights

`kv_cache_layout` decides how many requests fit. Use `gqa_kv_cache_layout` for plain
GQA. Otherwise build a `KvCacheLayout` with one `KvCachePart` per kind of state
(`simulator/engine/src/contract/kv_layout.rs`; L4 explains the parts, their placement on
ranks, and the engine's overhead). Derive the parts with
`dev-calculate-kv-cache-capacity`. If you have a vLLM log, test the layout against
its "Maximum concurrency" line.

`weight_layout` (`simulator/engine/src/contract/weight_layout.rs`) lists the weight bytes per
GPU. The wiring step can also fill it from the config, as the Llama models do.

## 9. Look at the result

This needs the selector from `impl-wire-new-arch`, but no GPU and no profile rows.

```bash
CASE='{"groups":[{"prefill_chunk_pairs":[[0,2048]],"decode_kv_lens":[900]}]}'
uv run python -m launcher export <preset> --batch "$CASE"
uv run python -m launcher export <preset> --batch "$CASE" --rank 0
uv run python -m launcher export <preset> --batch "$CASE" --rank 0 --memory
uv run python -m launcher export <preset> --batch "$CASE" --rank 0 --layout
```

| Flag | Shows |
|---|---|
| none | Every call: kernel, backends, Input, tensors, approximations. `+` launches, `-` does not. |
| `--rank R` | Only what rank R launches. With nested rank regions, `1/0`. |
| `--memory` | The size of every buffer, and the calls that write it and use it last |
| `--layout` | An address for every buffer; needs `--rank` |
| `--layout --layers 3-5` | The layout of these layers only |
| `--call NAME` | Calls whose name contains NAME |

Compare the list with the decision table. Every row must appear once, in the
engine's order, with one rank's shapes. Also export a decode-only, a prefill-only,
and a mixed batch, and check that the right calls launch.

## Tests

Test the shapes per rank, the batch rule, the KV layout, and each path the batch
selects. `PerfApiBridge::structure_only()` builds a model without `profile.db`.
`impl-wire-new-arch` adds the goldens.

```bash
uv run cargo test --release -p model-<name> --lib
```

## Done when

The model builds, its tests and `coupling_tests` pass, and the export matches the
decision table. Report the files, the partition, the paths, and everything left out
or approximated.
