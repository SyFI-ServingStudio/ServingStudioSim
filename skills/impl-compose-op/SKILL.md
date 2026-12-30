---
name: impl-compose-op
description: >-
  Write an L2 op under simulator/op/ over L1 kernels that already build.
  Not for adding the kernel (top-add-kernel) or the model program (impl-compose-arch).
---

# Implement an Op

An op is a function a model program calls. It records one call: which tensors it
reads and writes, and which L1 kernel launches it stands for. It adds no timing of
its own; every number comes from the kernels below it.

Read `doc/detailed_design/L2.md` first.

## 1. Look for an existing op

```bash
grep -n "pub use" simulator/op/lib.rs
grep -rln "<KernelName>Kernel" simulator/op/
```

Use an existing op when it launches the same kernels with the same Input. A
different width, dtype, or backend is not a reason for another op: the op reads
width and dtype from its tensors, and the model picks the backends.

| You need | Use |
|---|---|
| A launch of a kernel that has an op | that op |
| A small memory-bound launch with no kernel of its own | `op::elementwise` |
| The same tensor under another shape, no launch | `op::reshape`, or a `dsl::view_*` function |
| A launch the model leaves out | `dsl::omitted_launch` in the program (`impl-compose-arch`) |
| A kernel that no op launches | an atomic op (step 2) |
| One public call that launches several kernels, or picks launches from the batch | a compound op (step 3) |

If no kernel measures the launch, stop and run `top-add-kernel`.

## 2. Write an atomic op

Copy `simulator/op/silu_and_mul.rs`. It has three parts.

**The function the model calls**, `silu_and_mul(name, gate_up, intermediate)`:

- Check the shapes it depends on, and name the call in the message.
- Fill the kernel config from the tensors. The GPU is `dsl::gpu_name()`. Leave
  `backends` empty.
- Take the row count from the input: `dsl::tensor_info(tensor).row_count_source()`.
- Call `dsl::record_op(name, description, reads, new_outputs, in_place_writes)`. It
  returns the output tensors. List every tensor the launch reads, weights too.
  A buffer the launch updates goes in `in_place_writes`.
- If `language/recording/math.rs` has an `OpMath` variant for the operation, use
  `dsl::record_op_with_math`, so the program report can state its formula.

**A struct** with the kernel config and what the Input needs, usually a row-count
source. Derive `Clone` and `Debug`. Every field that decides the cost must be printed:
calls of one name whose `Debug` output is equal share one kernel.

**`impl SingleKernelOp`** for it:

| Item | Write |
|---|---|
| `type Spec` | The kernel's `KernelSpec`. |
| `config` | `&self.config`. The compiler fills in the backends. |
| `input` | The kernel Input for a batch. It is not priced when a `dsl::when` around the call does not hold. |
| `launches` | Whether it launches for this batch, such as only with decode requests. The default is yes. The price and the launch list both follow it. |
| `operand_names` | The engine's names of the reads and writes. Optional; the default lists them as `read_i` and `write_i`. |
| `approximation` | What the price leaves out or estimates, as `Approximation::PriceOnly(reason)`. The default is none. |
| `workspace` | Scratch buffers of the kernel. The default, `None`, means nobody has checked; an empty list means it has none. Not part of the price. |

### An op that `SingleKernelOp` does not fit

An op that has several slots or several launches writes the two traits itself.

**The `OpDescription`**, what the recording keeps:

| Method | Write |
|---|---|
| `fold_key` | A string with everything that decides the cost: kind, config, row-count sources. Two layers fold into one only if their keys are equal, so a missing field merges layers that differ. |
| `build` | Fill `config.backends` with `backend_defaults.backends_for::<Spec>(call_name, dtype)`, build the kernel, return the `BuiltOp`. |
| `operand_names`, `approximation` | As above. |

**The `BuiltOp`**, what runs each iteration:

| Method | Write |
|---|---|
| `compile` | `builder.leaf(name, kind, config)`, one per slot. |
| `eval` | Build the kernel Input from the batch and write one result per slot, in the order of `compile`. `eval_atomic_op` does it for one kernel. |
| `launches_slot` | Whether a slot launches for this batch. The default is yes. Override it when the batch decides. |
| `slot_launches` | The launches behind a slot, as `OpLaunches`. The default is one launch with the logged Input, which is right only when the kernel can be asked with that Input. How often the group repeats is not stated: the `Scale` in `compile` says it. |
| `workspace` | As above. |

`eval` receives `active: false` when a `dsl::when` around the call does not hold. It
must still write every slot, all zero, and must not query a kernel.
`eval_atomic_op` does this. If you write slots yourself, write `LeafMetrics::ZERO`.

A kernel whose Input type no op has used also needs a line in `log_inputs!` in
`simulator/kernel/slot_input.rs`.

## 3. Write a compound op

Use `simulator/op/attention.rs` with
`simulator/op/compound/flashinfer_attention.rs` as the example. The first
records the call and looks up the backends. The second holds the kernels and the
cost math, with its own `build`, `compile` and `eval`.

- **The slots are fixed at build time.** FlashInfer attention always has
  `kv_cache_append`, `prefill` and `decode`. A batch with no prefill writes zero to
  `prefill`. Never create one slot per request, chunk, or rank.
- **Launches that repeat go into one slot.** The prefill slot sums one launch per
  request (`prefill_inputs`). `eval` sums that list with `sum_launches` and
  `slot_launches` states the same list, so the two cannot differ. The deployment
  tests fail when they do.
- **A price that is not that sum needs a name.** If the op subtracts or averages
  kernel times, say how with `OpLaunches::priced_by`.
- **Return an error for a deployment the op cannot price**
  (`BuildError::InvalidProgram`), with the call name in it.
- **Put the shape math in plain functions** and unit-test them without kernels.

Keep a fused launch as one kernel. Attention priced as GEMM plus softmax is wrong,
because the engine never writes the score matrix.

## 4. Register it

In `simulator/op/lib.rs` add `mod <name>;` and
`pub use <name>::<function>;`. A compound file also gets a `pub mod` line in
`op/compound/mod.rs`.

Add the kernel kind and backend to `alignment/kernel_names.yaml` if they are missing.
`alignment.kernel_order` needs them to find the launch in a capture.

## 5. Test

```bash
uv run cargo check -p kernel -p language -p op --tests
uv run cargo test --release -p op --lib
```

- Test the Input math against numbers worked out by hand, including an empty batch
  and the edges where the op changes path.
- Do not test that a kernel returns its profiled time.
- The model's goldens cover the op inside a program (`impl-wire-new-arch`).

## Done when

The code compiles, the tests pass, and `launcher export` on a program that calls the
op shows the expected kernel, config, and Input. Report the function, its slots,
the kernels, and every approximation.
