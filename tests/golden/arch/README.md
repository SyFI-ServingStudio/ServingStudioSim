# Arch goldens

The numbers the hand-written archs (`simulator/src/arch`, `worklet`, `op`) gave, frozen so that the Unison DSL programs
(`simulator/src/unison`) can be tested against them after the hand-written archs are gone. While both exist, a test holds both to
the file: hand-written = golden = DSL.

```bash
just test-arch-golden                    # check everything; `just test-cpu` runs the tests that need no profile.db
just test-arch-golden glm52              # only tests whose path contains this
just update-arch-golden glm52            # re-record, and print what changed
```

Both run the release test binary, one process per test, on the CPU. They need `profiling/profile.db` and, through
`HF_HUB_CACHE`, the captures the presets name.

## What a file holds

`<model>/<test>.json.zst` belongs to one test. It is zstd-compressed JSON (`zstd -dc FILE | python -m json.tool`):

- `evaluations`: for one deployment and batch, every kernel that ran as (count, kernel, Input, result). The kernel is its kind and
  its config, the result its time, FLOPs, bytes and energy (shortest text that reads back to the same f32), the backend and the
  coverage flags. Then the f64 totals, and the Inputs of the slots that did not run.
- `built`: every kernel a model builds and how often one iteration visits it.
- `answers`: everything else the contract (`simulator/src/arch/contract.rs`) answers: KV layout, weights, partitions, accepted
  batches, bytes sent between pipeline stages. Fractions are texts, exact to the last bit.
- `kernels` and `inputs`: the texts the evaluations refer to by index.

Slot names and their order are not compared: the DSL names them differently. A deployment whose rows `profile.db` lacks is
compared without prices; its results then read `coverage=no_coverage`.

Two directories go through the entries a run builds a deployment with (`simulator/src/unison/deployment_tests.rs`):

- `deployments/<arch type>.json.zst`: every deployment of `presets/`, listed in `deployments.json`. `dsl_backends.json` holds the
  `backends` tables of three of them under the DSL's role names; the presets still have the hand-written slot names, which
  `unison: true` refuses.
- `options/<arch type>.json.zst`: one selector field changed at a time from a preset, for the values no preset uses
  (`options.json`, written by hand). `dsl_refuses` marks what the DSL program does not take.

`coverage.tsv` says which preset uses which deployment, which file holds it and how it is compared. After a change under
`presets/`:

```bash
uv run python tests/golden/arch/deployments.py   # deployments.json; --check only compares
just update-arch-golden deployment_tests
uv run python tests/golden/arch/coverage.py      # coverage.tsv
```

## What counts as equal

Kinds, configs, Inputs, results and counts are equal exactly, with these exceptions, each a call on the golden in the test:

- Totals: f64 within 1e-13 relative. A returned f32 total is held to the f64 sum of its own slots within 16 f32 epsilons,
  because the two sides add the slots in another order.
- `summing(kinds)`: the hand-written arch merges layers of the kind into one slot, averaged in f32; the time, FLOPs and bytes of
  the kind are compared as sums, within 8 f32 epsilons.
- `ignoring_idle_slots()`: the Inputs of slots that did not run are not compared. `ignoring_zero_row_inputs_of(kinds)`: only
  those the hand-written arch logs with zero rows.

## When a test fails

It prints the contexts that differ and, for each kernel, what changed (golden → now): the count, the config or Input fields, the
result fields with their relative change, or `missing` / `extra`.

A file that does not exist is an error; nothing records on its own.

## Re-recording

Record only when the numbers are meant to change, for example after a `profile.db` row was measured again or added:

1. `just test-arch-golden` before the change passes.
2. Make the change, then `just update-arch-golden`. For each file it prints how many contexts changed, how many runs of each kernel
   kind changed, and the first differences. Only the kinds whose rows changed should be listed.
3. Commit the files with the change that caused them, and name the kinds in the message.

While a hand-written arch exists, a recording takes its numbers and still holds the DSL program to them; a recording that finds a
difference between the two writes nothing.

## Removing a hand-written arch

In its tests, delete the lines that build it and every `golden.original…` line; keep `golden.check…`. The files stay as they are.
From then on `just update-arch-golden` records the DSL program's numbers. Once the presets name the DSL's roles, delete
`dsl_backends.json` too.
