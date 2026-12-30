# Arch goldens

One golden file per arch, with the numbers its deployments give: which kernels an iteration launches, their inputs, times and work, and what the
model answers to the worker. A change that moves any of them fails the test until the golden is recorded again.

```bash
just test-arch-golden                    # check everything
just test-arch-golden glm52              # only tests whose path contains this
just update-arch-golden glm52            # record again, and print what changed
```

Both run the release test binary on the CPU, one process per test (`tests/golden/arch/run.py`). They need `profiling/profile.db` and, through
`HF_HUB_CACHE`, the captures the presets name. `just test-cpu` runs the tests that need no `profile.db`.

## What a file holds

`deployments/<name>.json.zst` belongs to one test. To read it: `zstd -dc FILE | python -m json.tool`.

| Key | Holds |
|---|---|
| `evaluations` | per context (a deployment and a batch): the totals, and every kernel that ran as (count, kernel, input, result) |
| `built` | every kernel the model builds, and how often one iteration visits it |
| `answers` | what else the contract (`simulator/contract/lib.rs`) answers: KV layout, weights, partitions, accepted batches, bytes between pipeline stages |
| `kernels`, `inputs` | the texts the evaluations refer to by index |

A kernel is its kind and config. A result is its time, FLOPs, bytes, energy, routing imbalance, backend and coverage flags. An evaluation also lists
the inputs of slots that did not run.

## What counts as equal

Kinds, configs, inputs, results and counts must be equal exactly. Slot names and their order are not compared. The exceptions:

- Totals are compared as f64, within 1e-13 relative. The f32 total the model returns is held to the f64 sum of its own slots, within 16 f32 epsilons.
- A test may loosen the comparison with a call on its golden:
  - `summing(kinds)`: the time, FLOPs and bytes of a kind are compared as sums, within 8 f32 epsilons;
  - `ignoring_idle_slots()`: the inputs of slots that did not run are not compared;
  - `ignoring_zero_row_inputs_of(kinds)`: the same, only for inputs of these kinds with zero rows.

A deployment whose rows `profile.db` lacks is compared without prices. Its results read `coverage=no_coverage`.

## When a test fails

It prints the contexts that differ and, for each kernel, what changed (golden → now): the count, the config or input fields, the result fields with
their relative change, or `missing` / `extra`. A missing file, a context the file does not have, and a context the test does not reach any more are
errors too. A check never records.

## Record again

Only when the numbers are meant to change, for example after a `profile.db` row was measured again:

1. `just test-arch-golden` passes before the change.
2. Make the change, then `just update-arch-golden`. For each file it prints how many contexts changed, how many runs of each kernel kind changed, and
   the first differences. Only the kinds you meant to change should be listed.
3. Commit the files with the change that caused them, and name the kinds in the message.

## What is covered

`simulator/arch_selector/deployment_tests.rs` builds models the way a run does and gives each the same few batches, as much of
each as one step of the deployment holds (`simulator/testing/limits.rs`):

- tokens: the budget the arch is built for, else the largest `max_batch_tokens` of its presets' workers;
- requests: the model's own cap and the workers' `pd_decode_rank_cap`;
- context: the arch's `max_model_len`.

Decodes come first, and the prompt chunks share the tokens they leave. A batch written by hand goes through `StepLimits::assert_admit`, which
fails with the limit it exceeds. `deployments.py` writes the workers' limits to `deployments.json` (`worker_limits`); a deployment with a run that
sets no limit has none.

The files:

- `<arch type>.json.zst`: every deployment under `presets/`, listed in `deployments.json` with the preset's `backends`.
- `deepseek_v41_vllm_pp`, `ergo_vllm_mxfp4_pp`, `ergo_vllm_mxfp4_tp_attn_ep_moe` and `llama3_vllm_neuron_tp`: no preset uses them.

`glm53_flash_split_chunks` holds batches these do not have: prefill chunks split over ranks (`simulator/models/glm53_flash/programs/data_parallel/speculative_tests.rs`).

`coverage.tsv` says for each preset which deployments it uses, which golden file holds them, how they are compared and with which batches. After a
change under `presets/`:

```bash
uv run python tests/golden/arch/deployments.py   # writes deployments.json; --check only compares
just update-arch-golden deployment_tests
uv run python tests/golden/arch/coverage.py      # writes coverage.tsv
```

`deployments.py` needs the simulator binary and the captures.

## Rules the deployments do not reach

Refused inputs, thresholds and other batches belong in the model's `tests.rs`, as direct assertions that need no golden. Only when the numbers
themselves need holding, add a case to `deployment_tests.rs`, or a golden of its own. Give each evaluation a context name that is unique in the file,
then finish:

```rust
let mut golden = Golden::open("deployments/glm52_vllm_dsa_moe");
golden.check(&context, &evaluated);
golden.finish();
```

`check_kernels` compares what the model builds and `check_answer` one answer of the contract. `finish` reports the differences; a test that
never calls it fails. Record the file with `just update-arch-golden <test>`. The API is in `simulator/testing/golden.rs`.
