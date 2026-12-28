---
name: top-add-new-arch
description: >-
  Add a model architecture to ServingStudio Sim end to end: capture, split, kernels,
  ops, program, wiring, goldens, work label, alignment. Landing the finished model on
  main is dev-finalize-model-addition.
---

# Add a Model Architecture

This skill puts the steps in order. Each step has its own skill that says how to do
it. Finish and check a step before starting one that depends on it.

Only L1 kernels hold measured numbers. Everything above them combines those numbers.
For every part of the model, ask: is it measured, or built from things that are?

| Step | Skill | Result |
|---|---|---|
| 1. Capture | `operate-run-alignment`, profile step | The kernels a real engine launches, with times |
| 2. Split | `top-split-model-into-kernels` | A decision table: one row per launch |
| 3. Kernels | `top-add-kernel`, once per missing kernel | Rows in `profile.db` |
| 4. Ops | `impl-compose-op` | A function for each kernel the program calls |
| 5. Program | `impl-compose-arch` | The model builds |
| 6. Wiring and goldens | `impl-wire-new-arch` | A preset runs; goldens recorded |
| 7. Work label | `impl-add-model-work-label` | R6 and R7 in Optimality |
| 8. Alignment | `operate-run-alignment`, `top-align-with-framework` | Errors against the capture, each with a cause |

One session with parallel subagents: `dev-parallelize-arch-addition`.

Background: `doc/detailed_design/L2.md` (op), `doc/detailed_design/L3.md` (program),
`doc/detailed_design/L4.md` (compiled model), `simulator/engine/src/unison/README.md` (code
map).

## Modeling rules

Check every design choice, and every brief to a subagent, against these.

1. **Build the simplest model that matches the measurements.** Measure the effect of
   a framework rule before modeling it. Leave it out if the effect is within the noise
   of repeated runs.
2. **Set no artificial limits.** Accept every batch the framework accepts. If the
   framework takes another path above a threshold, price that path.
3. **Align across deployment settings.** The alignment Phase 2 cases span chunk size,
   concurrency, and context length.
4. **Key kernel rows on geometry and dtype only.** A deployment setting becomes part
   of a key only if a measurement shows it changes the kernel's time.
5. **Use generic profiling grids** over the full range, not the shapes of one workload.
6. **Decide from evidence.** Cite the framework source by file and line, and confirm it
   in a capture. Profile on the framework build that the serving run used.
7. **Keep shared code generic.** No model names in kernels or shared layers. Read every
   dimension from the checkpoint config.
8. **Report honestly.** Give every miss a cause you checked. Correct an earlier claim
   when a measurement contradicts it.

## 1. Capture

Do this first. The capture shows which kernels matter; source reading alone does not.

- Run only the profile step (`profile_kind: nsys`) on the engine and deployment you
  will model. It needs no simulator model.
- For MoE, run a second pass with `profile_kind: token_corpus` for expert routing.
- If the GPU is on another host, use `operate-run-remote-profile`.
- Keep the experiment directory; step 8 continues it.

Skip the capture only if the user explicitly agrees. Then mark every launch decision
in the table `inferred, unverified`.

## 2. Split

The table assigns each operation to an existing kernel, a kernel to add, an
`elementwise` placeholder, or a neighbor that already includes it. Sort it by
measured share. Stop and show it to the user before building.

## 3 and 4. Kernels and ops

Work from the largest share down. A small operation can stay an `elementwise`
placeholder; stop adding kernels when the remaining placeholders are too small to
matter for the error you need. Most rows need neither a kernel nor an op.

## 5 and 6. Program, wiring, goldens

The program needs a selector before `launcher export` can show it, so write the
selector early. Compare the export with the table, and only then measure missing rows
and record goldens.

If you have the parsed capture, compare the launch order:

```bash
uv run python -m alignment.kernel_order <simulation preset> --parsed <parsed.json>
```

It lists launches that only one side has, and compares the order for steps that run
on one stream. Give each difference a cause: a missing call, a wrong
fold, or an engine kernel that needs an entry in `alignment/kernel_names.yaml`.

## 7. Work label

Derive necessary work from the model's math, never from simulator kernels. The
formulas can be written any time after step 2; the location map needs the final call
names.

## 8. Alignment

1. Continue the step 1 experiment: `timing-predict`, label, `analyze`. Do not repeat
   the GPU profile.
2. Judge it with `top-align-with-framework`. The largest error names the next thing to
   fix. A large simulated slot with no measured kernel usually means the table folded
   it wrongly. A large measured kernel with no slot means the split missed it.
3. For each deployment, run alignment Phase 1 through all three checks
   (`--alignment-phase 1`).

## Stop and ask the user

- before skipping the capture;
- when a kernel needs other arguments, or a launch boundary is unclear;
- when the design departs from the design docs.

## Done when

- every row of the table has a kernel and a call, or a stated reason why not;
- `just test-cpu` and the model's goldens pass;
- `model.work` covers the intended deployments;
- alignment Phase 1 passes for each deployment, with a cause for every miss.

Then continue with `dev-finalize-model-addition`.
