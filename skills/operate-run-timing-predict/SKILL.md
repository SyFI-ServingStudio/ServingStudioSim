---
name: operate-run-timing-predict
description: >-
  Run offline timing-predict for explicit iteration, attention, or FFN batch
  shapes. Not for scheduler or workload simulation.
---

# Run Timing-Predict

Use timing-predict to cost explicit batch shapes without running the
discrete-event simulator. It builds the selected model CostTree and evaluates
each case once. There is no request trace, scheduler, simulation clock, or SLO.

Read `launcher/timing_predict.py` and `simulator/commands/timing_predict.rs` when the
config or cases grammar is unclear.

## 1. Choose the selector

A config contains exactly one outer `arch` selector:

| Target | Selector | Result |
|---|---|---|
| Unified or PD worker | `iter` | Full attention + FFN iteration |
| AFD attention pool | `attn` | Attention-side cost |
| AFD FFN pool | `ffn` | FFN-side section costs |

Run both `attn` and `ffn` configs to represent an AFD deployment. Their
cross-pool handoff is not a CostTree leaf and is not included. In-tree MoE
dispatch and combine communication remains included in the FFN cost.

## 2. Write the config and cases

Start from the nearest `presets/predict_*.json` file. Set:

- one typed `arch` selector and its model parameters;
- `gpu`;
- a fresh `log_dir`;
- `cases_file`, resolved relative to the config file.

For MoE models, first read and apply the
[shared popularity-file selection rule](../operate-run-simulation/references/moe-routing.md).
Select routing before running the predictor.

The cases file is a top-level JSON array:

- `iter` and `attn`: each case contains `groups`, one per expected attention-DP
  group. A group may contain `prefill_chunk_pairs` and either exact
  `decode_kv_lens` or `decode_count` plus `average_decode_length`.
- `speculative_iter`: like `iter`, but decodes are exact `decode_requests`
  `[kv_len, query_len]` pairs or `decode_count` plus `average_decode_length`
  (each request `[average_decode_length, draft_tokens + 1]`). `committed_rows`
  gives the rows each of those requests accepts, one entry per request; without
  it every draft is accepted. The cost log does not record accepted rows, so a
  case rebuilt from one lacks them. They move the price only of a model that
  folds accepted rows into recurrent state (KDA).
- `ffn`: each case contains `tokens_per_group`, one value per expected DP group.

Every field is used or refused with its name in the error. Do not mix exact
decode lengths with the average-length shorthand. A group holds
at most 65536 decode requests in either form (`MAX_DECODE_REQUESTS`). The number of
groups must match the selected architecture; use the validation error rather
than guessing the parallel degree.

## 3. Run the launcher

Run from the repository root:

```bash
uv run python -m launcher timing-predict presets/<config>.json
```

Multiple configs may be passed in one call, for example the two AFD halves.
Supported flags are `--build-type <build-type>` (default `release`),
`--no-analyze`, `--analyzer-essential-only`, `--no-plot`, `--dry-run`, and
`--no-gpu`. There is no `--override`.

By default the full analysis runs: every applicable Analyzer subject, the trace,
and the per-case iteration breakdown. `--analyzer-essential-only` runs only the
iteration breakdown and `kernel-time-share`, in milliseconds instead of about a
second; `--no-analyze` runs neither. `--no-plot` keeps the full analysis but
draws no PNGs.

To see which kernels one case launches, with their inputs and candidate backends, pass a
preset and the case to `launcher export` (no `profile.db`, no GPU; `launcher/README.md`):

```bash
uv run python -m launcher export presets/unified_aime.yaml \
  --batch '{"groups": [{"prefill_chunk_pairs": [[0, 4096]], "decode_kv_lens": [900]}]}'
```

Run `--dry-run` first on a new config. It builds the model, checks every case
against it, and prints one line per kernel with the `profile.db` specs a real
run would have to measure. It writes nothing and needs no GPU. `total: 0 / N specs
missing` means the real run needs no GPU either. A rejected case fails the dry
run with the same error the real run would give.

Pass `--no-gpu` when the run must not touch a GPU: the user asks, or the host's
GPUs are not yours to use. A missing row then fails with `GpuDisabledError`
(`measuring N missing profile.db spec(s) needs a GPU`) instead of being
profiled; the `cache build plan` lines printed just before it name the kernels. Report that error; do not drop
`--no-gpu` to get past it without asking.

Do not pin GPUs by default. A warm `profiling/profile_db/` needs no GPU. On a cold
cache, timing-predict first walks the model to collect every row it uses that
is missing, then has the profiling layer measure them all in one batch across
the idle GPUs it selects, and only then costs the cases. Do not precompute a guessed row list or
restrict `CUDA_VISIBLE_DEVICES` unless the user or machine policy requires it.

`--remote NAME` runs the same command on a machine from the untracked
`remote.yaml` (see `remote.example.yaml`) and blocks until `log_dir` is copied
back in full. Use it when the user asks. Run from the checkout root; `log_dir`
must be under `logs/`, and so must any config or cases file that is not
tracked. The remote runs with `--no-gpu --no-plot`, so a row missing there fails
instead of being profiled: run `--dry-run` here first and fill reported missing
specs here (or with `kernel-profile run --remote`). `--dry-run` itself never
goes remote. Do not create or edit `remote.yaml` or ssh setup unless asked; if
the remote fails to connect, stop and report it. Details: `launcher/README.md`,
"Remote execution".

If prediction or the cache fill fails, preserve the exact error and stop. Do not
report totals from an incomplete run. Use `operate-profile-existing-kernel` only
when diagnosing a specific registered kernel row.

## 4. Check the result

A successful prediction exits zero and writes `prediction.meta.json` plus its
cost artifacts under `log_dir`. Important outputs include:

- `prediction.cases.json`: snapshotted cases;
- `raw/cost_log/worker_predict_0.parquet` and its manifest;
- `reports/iter_breakdown.ans` and `payloads/iter_breakdown.json`: per-case
  CostTree totals and leaves, unless `--no-analyze`;
- `payloads/kernel_time_share_composition.json`: kernels ranked by their share,
  with a rollup by kernel kind, unless `--no-analyze`;
- trace and plot artifacts produced by the normal analysis path.

A timing-predict directory is explicitly cataloged as `timing_predict`; it does
not contain simulation `run_meta.json`, requests, throughput, or SLO results.
Use `operate-use-analyzer` to read user-visible prediction values after analysis
completes.

Report the selector, config and cases paths, command, `log_dir`, per-case totals,
and any profiling failure. For MoE, report the selected popularity file(s) or
the reason for uniform fallback. For AFD, report attention and FFN results separately.

## Boundaries

- Workload/scheduler simulation: `operate-run-simulation`.
- Querying or filling one registered kernel: `operate-profile-existing-kernel`.
