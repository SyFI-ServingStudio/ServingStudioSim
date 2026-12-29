---
name: impl-wire-new-arch
description: >-
  Make a finished model program selectable by an `arch:` tag, pair it with a worker,
  prove it with timing-predict, and record its goldens. Not for writing the program
  (impl-compose-arch) or a worker (dev-compose-worker).
---

# Wire a Model

A config names a model by its `arch:` block. This skill connects that block to the
program from `impl-compose-arch`. `doc/detailed_design/L4.md` shows the path.

Copy the closest existing model at every step. `llama3_dense_tp` is the smallest: search for
`Llama3DenseTp` and `llama3_dense_tp`.

## 1. Arch: `simulator/models/<name>/archs/<type>.rs`

One file per `arch` type, named after it. It holds:

- the params struct (`#[derive(Debug, Clone, Deserialize, ParamStruct)]`), named after the type in
  camel case, and its defaults. Mark every field that changes which kernel rows are needed with
  `#[param(cache_key)]`. Give a field the same value in `#[serde(default)]` and `#[param(default)]`.
  An MoE arch has `routing` with neither default, only its `choices`: a config must say where the
  expert load comes from. A dense arch has no `routing`, and goes in the `ROUTE_NOTHING` list of
  the tests in `simulator/arch_selector/config.rs`;
- `build(&self, name, gpu, bridge)`: reads the model config, checks the options, resolves expert
  routing, and calls the program;
- `impl ArchParams`: `model()`, `max_model_len()`, and for a speculative model `draft_tokens()`.
  **The compiler does not ask for `draft_tokens()`**; without it the model is treated as one
  without a draft.

What several archs of the model share goes in `archs/mod.rs`. No forward code belongs here.

## 2. Selector: `simulator/arch_selector/config.rs`

Add `Variant(<name>::archs::Variant)` to the enum of your kind and to the match in `arch()`:

| Enum | For |
|---|---|
| `IterArchSel` | Attention and FFN on the same GPUs: unified, PD, PP, speculative |
| `AttnArchSel`, `FfnArchSel` | One side of an AFD deployment |

The tag is the variant name in snake case. The launcher reads its schema from this enum.

## 3. Program: `simulator/arch_selector/programs.rs`

Add an arm that calls `arch.build(name, gpu, bridge)`:

| Function | For |
|---|---|
| `iterwise` | A model with one program per iteration |
| `speculative` | A model with a draft |
| `pipeline` | One model per stage |
| `attention_side`, `ffn_side` | AFD |

`iterwise`, `speculative` and `pipeline` end in a catch-all error, so a missing arm
compiles and fails at run time. `simulator/arch_selector/build.rs` calls these
functions; it needs no arm for a model.

## 4. Worker: `simulator/deployment/`

| File | Add |
|---|---|
| `unified.rs` | The variant in `ensure_worker`, with the worker it runs on. A speculative model is checked through `draft_tokens()` instead. List a pipeline model with those that run only under `pp`. |
| `pd.rs` | The (prefill, decode) pair, if the model runs disaggregated |
| `pp.rs` | A pipeline model |
| `afd.rs` | An attention or FFN side |

A variant missing from `ensure_worker` compiles and panics at run time. If no worker
fits yet, return an error that names the missing worker; `timing-predict` still works
without one.

## 5. Check without a GPU

```bash
uv run cargo check -p simulator --tests
uv run cargo build --release -p simulator
target/release/simulator list-params | grep <tag>
```

Write a preset, then run the exports of `impl-compose-arch`, "Look at the result".
Fix the program until every launch is right. A wrong Input found here costs nothing;
found later it costs a profiling run.

## 6. Prove the timing

Write a config and a cases file as in `operate-run-timing-predict`
(`presets/predict_llama3_8b_iter.json` and its cases file are an example). Cover a
prefill-only, a decode-only, and a mixed batch.

```bash
uv run python -m launcher timing-predict <config> --dry-run
uv run python -m launcher timing-predict <config>
```

The dry run checks every case and lists the `profile.db` rows that are missing. The
real run measures them on idle GPUs, or fails with `--no-gpu`. Do not write the list
of missing rows by hand, and do not pin GPUs.

In `reports/iter_breakdown.ans` under the log directory, every row of the decision
table must have a plausible time in the cases that launch it. A slot that is zero in
a case must be one that does not launch there.

## 7. Presets and catalogs

- A public preset goes in `presets/public/<checkpoint>/<tag>.yaml`; formats are in
  `public_api/README.md`.
- `model/arch_catalog.yaml` needs the tag and a reader-facing name.
- `model/catalog.yaml` needs the checkpoint.

`just test-presets` checks them.

## 8. Goldens

A golden is a file of recorded kernels, Inputs and results that later changes are
compared with. Read `tests/golden/arch/README.md`. Record every deployment that a
preset uses:

1. Add the tag to `arch_types!` in `simulator/arch_selector/deployment_tests.rs`.
2. Record:

```bash
uv run python tests/golden/arch/deployments.py
just update-arch-golden deployment_tests
uv run python tests/golden/arch/coverage.py
```

For an arch that no preset uses, add its deployment to `without_a_preset` in the same
file.

What the deployments do not reach goes in the model's tests as a direct assertion that
needs no golden: refused inputs, batches at the edge of a path, and that layer folding
keeps the work (`assert_same_work` in `simulator/testing/test_support.rs`).

Record only what you have checked against the decision table: a golden keeps a wrong
number as faithfully as a right one. Read the summary that the recording prints, then
check:

```bash
just test-arch-golden <model>
```

## Done when

`simulator list-params` shows the tag, the timing-predict run has no missing kernel, a preset
runs on its worker, and `just test-cpu` and `just test-arch-golden <model>` pass.
Report the tag, the workers, the missing rows, the per-case totals, and the goldens.
