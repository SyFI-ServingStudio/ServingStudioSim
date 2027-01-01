# `launcher.alignment_campaign` — the alignment matrix engine

One alignment run validates one workload. Validating a *model* means running a
matrix of them, because a passing aggregate over one operating point says nothing
about the others. This package drives that matrix.

It is a daily tool first and a regression guard second. The regression half is
one flag (`compare --record`) on top of the daily half.

**It generates no evidence.** Every phase it runs is one of the five
`launcher alignment` stage commands, invoked unchanged. What it removes is
retyping the same command fifteen times, hand-transcribing numbers out of JSON,
and re-deriving a tolerance from memory.

## Layering

```
  pack (data, one per model × precision × GPU)      engine (code, model-agnostic)
  ────────────────────────────────────────────      ───────────────────────────────
  campaign.yaml     cases × axes, variants     ──▶  render   ─▶ run dirs: phase configs + traces
  hosts/*.yaml      checkpoint/nsys/venv/GPUs  ──▶  run      ─▶ one phase, all ready cases
  label_rules/      order-independent rules    ──▶  label    ─▶ apply to fixpoint, then check
  acceptance.yaml   tolerances + rationale     ──▶  extract  ─▶ metrics.json (never hand-typed)
  traces/invariants.json  the workloads' sha256 ──▶  compare  ─▶ vs tolerance, vs golden
  expert_popularity.json  measured routing          check    ─▶ pack self-check (pure CPU)
                                                                   ▲
  tests/golden/alignment_<pack>/   recorded  ◀── compare --record ─┘
```

The split is the point. Formulas depend on the Analyzer report schema and not on
the model, so they live in `metrics.py`; copying them into each pack would create
N copies to keep in sync. Tolerances are a judgement about one matrix, so they
live in the pack. Machine facts live in the host profile, so moving a matrix to
another box is one file.

Measured routing inputs require `routing: popularity` alongside
`expert_popularity_file`, or `routing: corpus` alongside `token_corpus_file`, in
the variant arch. Synthetic `uniform`/`random` routing must omit both. One file
serves a speculative model's body and MTP layers either way. `check` rejects a
selector naming the other kind's file, a missing or unreadable artifact, an
unsupported schema version, and a corpus manifest whose payload is not beside
it. Rendering preserves the routing selector and converts pack-relative file
paths to simulator paths; it never falls back to uniform.

## Alignment Phase 1 and alignment Phase 2

A pack's cases fall into two groups, chosen per case with `phase`:

- **alignment Phase 1** (`phase: 1`): for each alignment — one checkpoint on one
  deployment, e.g. DeepSeek-V4.1 TP4/EP4 and DP4/EP4 are two — one case replaying
  the tracked `trace/diverse_100.csv` at its recorded arrival times, through Check
  1 (kernel), Check 2 (duty cycle) and Check 3 (E2E). It is what a model PR must pass.
- **alignment Phase 2** (the default): the whole matrix, Phase 1 cases included.
  It runs end to end from the pack with no hand edits, so it can be handed to
  someone else as an issue.

`render`, `run`, `label`, `extract` and `compare` take `--alignment-phase {1,2}`.
`1` works on the Phase 1 cases only; a pack with none is an error. `2` is the
full matrix, the same as omitting the flag. It is unrelated to `--phase`, which
names a pipeline step (`profile_nsys`, `simulation`, ...).

An illustrative Phase 1 case (no pack declares one yet; the index, name and
variant are placeholders):

```yaml
cases:
- index: 30
  name: tp4_diverse_100
  variant: tp4_c2048_s64
  phase: 1
  workload_trace: {path: trace/diverse_100.csv}  # tracked, replayed byte for byte
  profile_arrival_mode: trace-timed              # recorded arrivals, no `rate`
  simulation_arrival_mode: trace_timed           # rendered with request_rate: 1.0
  attn_gpu_memory_gb: {status: from_capture}
  speculative_acceptance: {status: from_capture}                     # speculative models
  speculative_acceptance_by_output_position: {status: from_capture}  # speculative models
  # ... max_model_len, gpu_memory_utilization, capture_seconds, device_role, purpose
```

## Verbs

```bash
python -m launcher alignment-campaign check   --pack <pack_dir>
python -m launcher alignment-campaign render  --pack <> --host <> --out-root <> [--case 01] [--alignment-phase 1|2]
python -m launcher alignment-campaign run     --pack <> --out-root <> --phase <P> [--alignment-phase 1|2] \
                                              [--case ...] [--dry-run] [--refresh] [--resume] [--capture-only]
python -m launcher alignment-campaign label   --pack <> --out-root <> [--alignment-phase 1|2]
python -m launcher alignment-campaign extract [--pack <>] --runs <dir[:dir]> --out metrics.json [--alignment-phase 1|2]
python -m launcher alignment-campaign compare [--pack <>] --measured metrics.json \
                                              [--json|--markdown] [--record] [--alignment-phase 1|2]
python -m launcher alignment-campaign bundle  --pack <> --host <> --out-root <> --dest <new dir> \
                                              [--case ...] [--alignment-phase 1|2] [--upload <dataset> [--no-pr]]
python -m launcher alignment-campaign verify-bundle --pack <> --out-root <> (--bundle <dir> | --from-hf <repo>@<rev>:<path>) \
                                              [--check-only] [--replace]
```

`--pack` is **optional for `extract` and `compare`** — the read side. Point
`--runs` at a single one-off run directory and you get its numbers by the same
formula table, judged against the engine defaults, with no golden involved. That
makes the tool useful before a pack exists, which is exactly when a new model is
being aligned. `--pack` adds the tolerance overrides, the recorded baseline, and
`--record`.

`render`, `run`, `label` and `check` always need a pack: a case that was never
declared cannot be rendered.

### `run --phase P`

**The batch axis is one phase across N cases, never one case across N phases.**
There is no `--all` and never will be. `alignment/README.md` states "no phase
implicitly launches the next one"; at matrix scale that invariant keeps the
human inspection point between phases, while fanning one phase out across cases
only removes keystrokes. `skills/operate-run-alignment` asks for exactly this
shape: shared prerequisites once, then the cases in parallel with their exit
codes collected separately.

Profile passes read only their rendered config, never each other, so they are the
one kind of phase that may be named together:

```bash
# in the GPU job: every capture, on as few servers as the cases allow
python -m launcher alignment-campaign run --pack <> --out-root <> \
    --phase profile_workload --phase profile_nsys --capture-only
# after it, on a CPU: extraction, NSYS export and parsing (N at a time)
python -m launcher alignment-campaign run --pack <> --out-root <> \
    --phase profile_workload --phase profile_nsys --parallelism <N>
```

Passes whose servers are launched the same way run on one server, whatever their
case (`alignment/README.md`, "Passes that share a server"); `--dry-run` lists the
servers and which passes each captures. A pass that differs in `max_model_len`,
chunk size or any other server setting gets its own. Order in the pack does not
matter. Without `--capture-only` one command does both steps, the CPU work after
the last capture, so that it never disturbs an engine being timed; the job then
holds its GPUs through the parsing. A captured but unfinished pass
(`capture.json`, no marker) is only finished, never captured again.

Execution reuses the launcher's existing machinery rather than reinventing it:
`ResourceScheduler` for in-process budgets, `LauncherLeases` for cross-process
exclusion, `RunJournal` for per-case stage state and exit codes, and the shared
`.complete` marker from `launcher/process/markers.py`.

Each case×phase carries its own marker, so a failure in labeling or analysis
never costs a repeat of the capture before it. A completed case is skipped;
re-running it takes an explicit `--refresh`. `--dry-run` prints the planned
commands plus, for every excluded case, *why* — already complete, or missing a
named input. Planning is a pure function (`execute.plan_phase`), which is what
makes it testable on CPU.

`--runtime image` (the default) runs each new capture of a profile pass in its engine's
reference image (`vllm`, `sglang`; `reference_engines/README.md`) (`alignment/README.md`, "In-image capture"); the host keeps scheduling,
markers and journal, GPU choice and outputs. Every other phase, and `--resume`,
runs on the host from the capture's files. `--runtime host` captures in a host
venv with no autotune guard or preflight and is strongly discouraged.

For `--phase simulation`, worker settings come from `simulation.yaml`, including
`gpu_time_multiplier`; a case with `from_capture` inputs gets that file written
by `run` from its workload pass (see `campaign.yaml` below). Kernel analysis is an independent phase, not a
prerequisite for simulation. The campaign never reads a case's own calibration
report back into that case. A pack may instead declare one top-level, calibrated
`gpu_time_multiplier` (`value`, `status`, `derived_from`, `evidence`) measured on
a workload outside the matrix, for example the `recommended_gpu_time_multiplier`
of a reference trace's kernel-align. Rendering writes that value into every
case's simulated worker. Without the declaration it renders the neutral 1.0. A
variant may not set it. Each case's own recommendation stays a reported metric.

`extract` also includes `provenance.request_population_audit` for E2E results.
Independent CSV traces resolve simulator IDs by input row order, then validate
the measured and simulated request contracts. Audit failures block comparison
eligibility. Missing legacy identity evidence is reported explicitly; it is not
presented as a successful identity check. Observed-conditioned trace manifests
are included in provenance when their output hash matches the selected trace.

### Handing captures off: `bundle` / `verify-bundle`

The profile passes need the GPUs; everything after them does not. So a matrix
can be handed to someone with the hardware as an issue: they run the profile
steps from the pack and return the capture directories, and the maintainer runs
the rest. `bundle.py` is the contract.

- **What is sent.** Every profile pass directory of the selected cases, file
  for file, except the nsys `.sqlite` export (`alignment profile --resume`
  re-exports it from the `.nsys-rep`, which is sent), plus the trace each pass
  replayed (`<case>/<pass>.trace.csv`). `bundle.json` lists each file's sha256
  and size, each pass's state (`complete`, `incomplete`, `missing`), the pack's
  `campaign.yaml` sha256 and the ServingStudioSim commit.
- **Scrubbing.** `--host` must be the profile the captures ran with. Text files
  have the host's paths replaced by `${...}` placeholders: capture dir, case
  dir, out root, checkout and workspace, home, the host profile's paths and
  checkpoints, and every mount source the capture recorded. The user and host
  name are replaced as whole words (names under 5 characters are not
  replaced); GPU UUIDs become `GPU-<n>`. Then every file, binaries included, is
  searched for the home, every non-shared host path, and the user and host
  name (5 characters or more, anywhere), and any hit refuses the bundle. A hit in an `.nsys-rep` is fixed
  where the capture writes it, never by dropping the file: e.g. the autotune
  preflight variable carries the container's path
  (`alignment/image_runtime.py:container_cache_path`). Captures taken before
  that fix are refused and have to be recaptured to be published.
- **Credentials.** Every file is also searched for API keys, tokens and
  passwords; a hit refuses the bundle and is named without its value. nsys
  copies the environment of every process it can read into the report, so older
  host captures hold whatever any of that user's shells exported
  (`alignment/profiler/README.md`). Do not share those by any other route
  either. The search cannot see into compressed parts of a report, so a report is
  bundled only if the record its capture left beside it
  (`<case>.privacy.json`) lists nothing. Captures without one, and raw `.qdstrm`
  files, are refused.
- **Published as is.** GPU model, count and driver; the engine image; the model
  snapshot; server logs and the kernel timeline. nsys stores each GPU's bare
  UUID in the `.nsys-rep`; it cannot be scrubbed there, so it is published.
- **Where it goes.** A public Hugging Face dataset,
  `UW-SyFI/servingstudio-alignment-captures`, under `<pack>/<bundle dir>/`.
  `--upload` opens a dataset PR, so a contributor needs no write access.
  `verify-bundle --from-hf` accepts only a pinned revision: a commit sha or the
  PR ref (`refs/pr/<n>`).
- **What the maintainer checks.** `verify-bundle` accepts only the case's own
  profile pass names and safe relative paths; re-hashes every file and rejects
  a changed, missing or unlisted one; reads the conditions again from the
  hashed capture (the image in `container_run.json`, the model snapshot in
  `profile.yaml`, the GPU in `profile_result.json`, the bundled trace) and
  compares them with what its own checkout renders. A mismatch, or a condition
  either side cannot state, is an error (so a checkpoint outside the HF hub,
  which has no `snapshots/<sha>` to compare, cannot be verified), as is a different `campaign.yaml`; a
  different commit is a warning. A pass marked complete must contain its
  phase's required artifacts. Nothing is placed unless every check passed.
  Each pass is then staged beside its case directory, its completion marker
  written last, and renamed into place, with the structural placeholders
  restored so the capture's `log_dir` names where it now lives. Every metric is
  then computed locally by the ordinary phases.

An issue that hands a matrix off names the pack and commit, the reference
image tag, the model snapshot and the GPUs; gives the command block of
`skills/operate-run-alignment` up to the profile steps plus the `bundle`
line; and asks that a failing step be reported with its bundle rather than
worked around by editing a config.

### `label`

`initialize`, then apply the manifest's rules repeatedly until the label
**state** stops changing, then `check`. The termination test is state equality,
not "no rule fired": `apply_rules` counts an overwrite as applied even when the
new label is byte-identical, so a fired-count loop would run to its cap every
time. Sweeps are needed at all because a rule may read its neighbour's
operation, which an earlier sweep is what writes.

The rules are a **set**, not a sequence. Every file the manifest names is loaded
and the union is applied, so no label may depend on which rule is tried first.
Two checks hold that: `subsumptions` proves an order-dependent pair from the
rule text alone and runs in `check`; `disagreements` observes one against a real
capture at the fixpoint and runs here. A manifest that still declares
`ordered_rule_files` is rejected rather than silently reordered.

`unfired` is a drift signal worth reading — a rule that matches nothing across
every case in the pack is dead weight left over from an older inventory.

## Pack layout

Packs live in `presets/alignment/<pack>/`, not `tests/fixtures/`: they are run
inputs, used to drive real GPUs.

```
presets/alignment/
  hosts/
    example.yaml            template for a new machine — the only tracked one
    *.yaml                  gitignored: a real profile is nothing but absolute paths
  <pack>/
    campaign.yaml           the matrix: variants (topology) × cases (operating points)
                            plus `recorded_on`, the recording machine as facts
    acceptance.yaml         tolerances + a written rationale per exception
    expert_popularity.json  measured routing demand, if the model consumes it
    label_rules/            manifest.json + the rule files it names
    traces/invariants.json  each trace's sha256; the rows themselves are not
                            committed — `shapes` x `repeats` in campaign.yaml is
                            the trace, and `render` generates it
```

### `campaign.yaml`

A **variant** is a topology: `deployment`, `gpu` (the canonical name from
`gpu/spec.json`), `checkpoint` (a key into the host profile), `engine`,
`backend`, `server`, `arch`, `worker`, `input_builder`, `label_rules`, and
`profile_passes`. A proposer that ships as its own checkpoint (DFlash2) is named
by `draft_checkpoint`, another host key: the variant's `--speculative-config`
omits `model` and rendering fills it with that checkpoint's path.

`arch` is an **open dict** validated against the tag's parameters in the
Rust-exported `deployment_schema.json` via `Registry.arch_params`. It is not a
field union baked into this engine — that is what lets a new model land as a new
pack with no engine change. It is also written **once**: `launcher/alignment.py`
already projects `simulation.yaml`'s arch/gpu/backends into the timing-predict
config, so the pack renders the simulation preset and nothing copies arch fields
to a second place.

`profile_passes` is a **list** of `{kind, name, trace}`, not a fixed pair.
GLM-5.2 runs two (`nsys` + `workload_metrics`); the archived Llama3-8B alignment
ran one. `name` is simultaneously the config stem, the artifact directory, and
the `--phase` argument, so adding a pass touches no enum.

Each pass can also set `warmup: true` (default false). This renders
`workload.warmup: true` for that pass, using req-frontend's bounded warmup,
drain, prefix-cache reset and measurement boundary. vLLM variants must enable
server load tracking. Warmup does not alter either materialized trace.

A variant may set `prewarm` (`prompt_lengths`, optional `max_tokens`, `seed`,
`timeout`), rendered into its `nsys` and `workload_metrics` passes as the
profile's `prewarm` block: requests that compile per-shape kernels before
measurement. Its lengths are the variant's, e.g. its kernels' M buckets up to the
variant's chunk size.

A **case** is one operating point: `max_model_len`, `max_concurrency`, the two
arrival modes, `gpu_memory_utilization`, `capture_seconds`, `device_role`, its
`workload_trace` (and `kernel_trace` where the NSYS capture is bounded
separately), plus `purpose` and `coverage` so the matrix explains itself, and
`phase` (1 or 2, default 2; see above).

A trace is either generated (`file` + `shapes` x `repeats`) or a tracked file
(`{path: trace/diverse_100.csv}`, repo-relative). A tracked file is replayed
byte for byte, ids and arrival times included, and `check` compares its sha256
with `traces/invariants.json` like a generated trace's. A trace-timed case
normally needs a calibrated `rate`, because a generated trace's arrivals are a
1 req/s placeholder; a tracked trace instead replays its recorded arrivals,
with no `rate` on the profile side and `request_rate: 1.0` in the simulation.

Optional per-case `chunk_size` sets both server `max_num_batched_tokens` and
worker `max_batch_tokens`. CUDA graph capture size remains a separate variant
setting. Optional calibrated `speculative_acceptance` supplies one conditional
probability per draft position. Rendering preserves the real-engine trace and
writes a separate `trace_speculative.csv` for the simulator with its required
`speculative` input tag. Architecture depth, worker depth and vector length must
agree, and both depths must be stated rather than defaulted, since the two
speculative archs default differently. The speculative worker, not a particular
arch tag, is what makes a case speculative. Borrowed calibration remains marked
`provisional`.

Acceptance can depend on output position. On GLM-5.3 DFlash2 over enwik9, for
example, tokens per verify round rose from about 2.6 over the first 128 output
tokens to 5.5-7.6 beyond 2048. A single case-wide chain is token-weighted, so it
gives short requests the acceptance of long ones. Optional calibrated
`speculative_acceptance_by_output_position` refines the chain, and requires it.

```yaml
speculative_acceptance_by_output_position:
  value:
  - {from: 1, p: [...]}    # K + 1 probabilities of 0..K accepted drafts per round
  - {from: 128, p: [...]}  # ascending `from`; the last bucket is open-ended
  status: measured
  derived_from: ...
```

Each `p` is measured from the workload pass's `decode_request_progress`, bucketed
by `output_tokens_before`. Rendering folds the buckets a request's declared
`output_len` crosses into that request's `accept_rate` chain, weighting each
bucket by the verify rounds it costs (`render.acceptance_chain`). This stays
predictive: it pools every request by position and reads only the trace's
output length. Replaying each request's own realized acceptance would condition
on the measured run.

Two case fields carry more weight than their size suggests:

- **`attn_gpu_memory_gb` and `rate` are `Calibrated`**, not plain numbers. Each
  records `value`, `derived_from`, `evidence`, and `status: measured |
  provisional | from_capture`. These are *measured* prerequisites — KV capacity is read out of a
  workload-only server log, the open-loop rate comes from a saturation run — and
  the generator scripts this replaced shipped a literal
  `# provisional; replace after saturation calibration` next to a hard-coded
  value. Separating the two means re-rendering on a new machine cannot silently
  inherit a stale calibration. `check` warns on any `provisional`; `compare
  --record` refuses to write a golden that depends on one unless
  `--accept-provisional` is passed, and then names the provisional fields in the
  provenance sidecar.
- **`from_capture`** (`{status: from_capture}`, nothing else) is for
  `attn_gpu_memory_gb`, `speculative_acceptance` and
  `speculative_acceptance_by_output_position`: the case's own
  `workload_metrics` pass is the measurement, and nobody copies it by hand.
  `calibration.py` reads the chain from `spec_decode_metrics.json` (position 0
  is `accepted[0] / num_drafts`, position k is `accepted[k] / accepted[k-1]`),
  the output-position buckets from the pass's `metrics_jsonl`
  (`buckets_from_metrics`: `decode_request_progress` rounds binned by
  `output_tokens_before` at 1/32/128/512/1024/2048/4096/8192, a bucket under 50
  rounds merged into the previous one and a first bucket under 50 rounds merged
  into the second, depth = the arch's `draft_tokens`),
  and the per-rank KV pool from the vLLM server log (the smallest rank's
  `Extended KV cache to N blocks (X GiB)`, else `Available KV cache memory: X
  GiB`; `X * 2**30 / 1e9` GB). SGLang has no extractor: its log gives
  `max_total_num_tokens`, which needs a per-token byte size to become GB, so
  `check` rejects `from_capture` there. `render` leaves `simulation.yaml` out
  until the pass has run, and `run --phase timing_predict|simulation` blocks
  with the reason until then. Once it has, `run` writes `calibration.json`
  (each value with its source file, relative to the case directory), the
  simulation preset and `trace_speculative.csv` just before launching. A
  resolved field counts as measured. When `run` finishes the simulation it
  records the sha256 of the preset and `calibration.json` it ran with, and a
  copy of that calibration, in `simulation/campaign_inputs.json`. A later
  change to either file, or a re-run workload pass that now resolves to other
  values, makes the simulation not complete, and the next `run --phase
  simulation` re-runs it with `--refresh`. `extract` copies the recorded
  calibration (never the live file) into the case's provenance, `compare`
  prints it, and `compare --record` writes it into the golden's provenance
  sidecar (merged per case, like the golden values) and refuses a from_capture
  case whose simulation recorded none.
- **`acceptance_structure`** (pack top level, optional) is
  `{status: legacy_single_chain, reason: <why>}`: the pack's speculative cases
  carry only the case-wide chain because their captures cannot give the
  by-output-position buckets. Without it, `check` fails a speculative case that
  lacks `speculative_acceptance_by_output_position`; with it, `check` warns and
  prints the reason. Only the two GLM-5.2 spec5 packs declare it.
- **`analyze_iterations`** overrides the profiler's whole-capture default with a
  stable numbered excerpt, counted from the first measured iteration (0). Use it when the accepted evidence population is a
  particular iteration interval that must remain fixed even if capture duration
  later changes.

`raw_overrides` is the escape hatch for a field this schema has not learned yet.
`check` warns when a pack uses it — it is a place to record a gap, not a place
to live.

### `acceptance.yaml`

`analyzer_schema` pins the report versions the tolerances were written against;
`compare` refuses to record against a run that disagrees. `tolerances.default`
covers every metric in the formula table; `tolerances.per_case` overrides, and
**every override must carry a `rationale`** — the precedent is
`alignment/load_generator/req-frontend/src/bin/selfcheck/check.rs`, which makes
`tolerance_rationale` a mandatory field rather than an optional comment. A
tolerance without a reason is indistinguishable from one widened to make a red
number go away.

`warn_fraction` is a single knob: a value consuming more than that fraction of
its tolerance is WARN rather than OK. One knob rather than a second per-metric
threshold, because "close to the declared edge" is the actionable signal and
nobody has the data to set fifteen separate warn bands.

## Metrics

`metrics.py` holds the formula table, grouped tight → loose in the order
`skills/top-align-with-framework` prescribes: kernel timing, then duty cycle and
workload structure, then end-to-end. `ratio(sim, meas) = (sim/meas - 1) * 100`.
Each metric's formula string is printed with its result and written into the
golden's provenance sidecar, so the derivation stays visible without living in
every pack.

The table **pins the report `schema_version` it reads** rather than adapting to
whichever one it is handed: `iteration` 3, `e2e` 1, `workload` 1 — the versions
the analyzer emits today (`ALIGNMENT_ITERATION_SCHEMA_VERSION`, `io::SCHEMA_VERSION`).
Anything else lands in a case's `issues` and clears `available`, so it becomes an
unavailable case rather than a wrong number.

Adapting was the alternative, and it was tried: `iteration` 1 carried no
`comparison` block, so its kernel error was an unweighted per-iteration mean
where 2 is duration-weighted over all iterations. Supporting both meant either
two metric names to keep aligned forever, or one golden key whose statistic
turned over with the schema. Since nothing emits 1 any more, refusing it costs
nothing and removes that whole class of question.

`extract` reads only the three small reports (iteration, e2e, workload). It never
opens `alignment_kernel_inventory.jsonl`, whose largest instance is 338 MB.

## Comparison and goldens

`compare` performs two independent judgements and does not blend them:

- **Acceptance** against `acceptance.yaml`: OK / WARN / FAIL, non-zero exit on
  FAIL. This is a declared threshold, following `analyzer/rust/src/conservation/workload.rs`.
- **Drift** against the recorded golden: warn only, per `skills/dev-run-tests`'
  "goldens are monitors, not thresholds".

Goldens live in `tests/golden/alignment_<pack>/<gpu_name>.json` with exactly the
shape of the existing store — flat `{key: float}`, sorted keys, trailing newline.
Keys are `<variant>/<case>@<metric>`, so a new topology is a new key prefix and
nothing migrates. `launcher/golden.py` holds the one storage implementation that
both `compare --record` and `pytest --update-golden` use.

That a production command writes under `tests/` is a real wrinkle. It is the
lesser evil: a second golden store would have to be kept consistent with the
first, and the alignment numbers are exactly the kind of thing the existing store
exists to hold.

## Files

| File | Contents |
|---|---|
| `pack.py` | Pack/variant/case dataclasses, `Calibrated`, YAML loading, host profiles |
| `packfile.py` | The `campaign.yaml` writer every `make_pack.py` uses: scalar lists in flow style |
| `render.py` | Phase configs and traces from a `(case, variant, host)` triple |
| `calibration.py` | `from_capture` inputs read from a case's workload pass; `calibration.json` |
| `check.py` | Pure-CPU pack self-check; trace invariants; cross-phase consistency |
| `execute.py` | Phase planning (pure) and execution (scheduler + leases + journal) |
| `label.py` | Applying the rule set to a fixpoint, then `check` |
| `metrics.py` | The formula table, pinned to one report schema per report |
| `extract.py` | Run directories → `metrics.json` |
| `compare.py` | Acceptance, drift, `--record`, text/markdown/JSON rendering |
| `cli.py` | Argument parsing and verb dispatch |

`tests/test_alignment_campaign.py` is parameterized over **every** pack under
`presets/alignment/*/`, so a new pack inherits the gate without touching the
test.
