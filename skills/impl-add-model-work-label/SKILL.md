---
name: impl-add-model-work-label
description: >-
  Add a model's necessary work to model.work and map it to simulator slots, so
  Optimality can report R6 and R7. Not for simulator timing.
---

# Implement Add Model Work Label

Own the independent `model.work` accountant for one architecture family. The
accountant answers what work the model must perform from the model config and
workload alone. Never derive minimum FLOPs or bytes from simulator kernels,
`CostTree` shapes, profiler rows, or achieved-work logs; doing so would make
redundancy self-referential.

Use the simulator tree only after the semantic work inventory is fixed, to map
semantic rows onto stable, exact location names.

## Preconditions

- `top-split-model-into-kernels` has established the true architecture from HF
  modeling code, a paper, or another authoritative implementation.
- The model config exists and its exact `architectures[0]` value is known.
- Before writing a location map, the model runs in the simulator and its call names
  are stable. The independent builder and golden tests may be written earlier.

If the architecture math is unresolved, return to `top-split-model-into-kernels`.
If call names are still changing, finish `impl-wire-new-arch` before mapping them.

## Read First

- `model/work/README.md` for the accountant, segment, parameter, and validation
  contracts.
- The target `model/config/*.json` and the architecture evidence produced by
  exploration/splitting.
- The closest files under `model/work/attention/`, `model/work/ffn/`, and
  `model/work/models/`.
- `model/work/registry.py` and `tests/test_model_work.py`.
- For location maps, `analyzer/rust/src/optimality/location.rs`,
  `analyzer/rust/src/optimality/call_locations.rs`, the call names that
  `launcher export` prints, and the closest file under `model/work/location_maps/`.

## Workflow

### 1. Establish the independent inventory

Write down, from the true model implementation:

- exact architecture string and layer schedule;
- attention mechanism, head geometry, cache/state shape, and prefill/decode
  behavior;
- FFN dimensions, routed/shared experts, top-k, and router behavior;
- embeddings, output head, norms, parameter tying, and dtype assumptions;
- formulas for compulsory FLOPs, parameter bytes, and persistent state traffic.

Do not use ServingStudio Sim's partitioned or fused kernel shapes as evidence for these
formulas.

### 2. Compose or extend the accountant

- Reuse an existing `AttentionSpec` or `FFNSpec` when its math matches.
- Add a mechanism under `model/work/attention/` or `model/work/ffn/` only when
  no existing one has the same math.
- Keep the per-model builder under `model/work/models/` thin: parse config fields
  and compose specs.
- Represent heterogeneous schedules with `LayerStack`; use stable tags that
  produce meaningful semantic segment prefixes. Declare each stack's `layers`: the
  analyzer uses them to tell apart slots of different layer kinds.

### 3. Register the architecture

Register the builder in `model/work/registry.py` under the exact
`architectures[0]` string. Preserve the hard failure for unknown architectures;
silent fallback would label unsupported models incorrectly.

### 4. Add hand-derived goldens

Extend `tests/test_model_work.py` with independently calculated expectations for
representative prefill and decode workloads:

- total and activated parameter counts;
- FLOP buckets and compulsory byte buckets;
- scaling invariants for sequence length, sampled positions, layer schedules,
  and expert activation where applicable.

Do not calculate expected values by calling the implementation under test.

Run:

```bash
uv run pytest tests/test_model_work.py
uv run python -m model.work <config> --prefill 8192@0 --json
uv run python -m model.work <config> --decode 256x4096 --json
uv run python -m model.work.parameter_counts <config>
```

Choose smaller representative shapes when the architecture requires different
inputs, but cover both prefill and decode semantics.

### 5. Map the work to slots

A slot is one priced leaf, named `{model_name}.{call name}` plus a suffix for a
compound op, such as `unified.lm_head`. The analyzer has to know which semantic rows
of `model.work` each slot covers. Two files say so.

**The location map**, `model/work/location_maps/<name>.json`. A location is a named
place in the model. The map lists its `arch_types` and, for each location, the
semantic rows it covers:

- Use every semantic row exactly once.
- List every location that is not communication exactly once. A location with no
  necessary work gets an empty list.
- End each location name with the call name, after a dot. `pd.attn_block.qkv_proj` in
  `llama3_pd.json` is the location of the call `attn_block.qkv_proj`.
- Never derive minimum work from the slot being mapped.

**The call names**, `model/work/call_names/<family>.json`. Write this only for calls
whose name differs from the end of their location. It maps `"<call>[.<suffix>]"` to
that ending, or to a list of endings.

How the analyzer matches a slot:

1. It takes the locations that end in the call name, after translation. If several
   calls fit one location, the longest call name wins.
2. It keeps those whose semantic rows cover the slot's layers. The same call name in
   dense and MoE layers is told apart this way.
3. If one slot prices layers of several locations, it merges those locations into one.

Every slot needs a location, and every location with semantic rows needs a slot.
Otherwise the whole worker stays without attribution, and `caveats` gives the reason.

If a deployment has no correct map, report it as unsupported instead of claiming
full R6/R7 readiness.

### 6. Verify the analyzer handoff

For a first check, run `timing-predict` with analysis and look in
`reports/optimality_batch_locked_report.json`:
`composed_necessary_work_available` must be true, and
`composed_location_mapping_ids` must name your map.

Then run a small simulation for each mapped deployment and inspect one exact,
`batch_locked` iteration through the analyzer. Confirm:

- `necessary_work_available=true` and the expected mapping id is reported;
- every non-communication kernel receives the intended necessary-work mapping;
- aggregate minimum work reconciles with `model.work` for the same workload;
- R6 necessary-work coverage and R7 redundancy are present and numerically sane.

Use `operate-run-simulation` to launch the run and `operate-use-analyzer` to read
the exact iteration; do not substitute sweep-level or UI-derived numbers.

## Completion Report

Return the architecture string, reused and added specs, builder and registry paths,
golden-test results, supported location-map/deployment ids, and exact-iteration
R6/R7 evidence. Explicitly list any deployment that remains unmapped.
