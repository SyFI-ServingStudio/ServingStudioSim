# ServingStudio Sim Alignment

Alignment exchanges evidence in both directions: measured framework runs validate
ServingStudio Sim predictions, while ServingStudio Sim predictions provide the reference used to
attribute framework changes. Both directions consume the same normalized Nsight
evidence; their comparison policies remain separate.

The framework-to-simulator path is an explicit phased workflow; each phase has
one config and one disjoint artifact root. The
GPU-cycle duty-cycle correction (`gpu_time_multiplier`) is an explicit worker
setting. The analyzer's **kernel-align** pass can recommend a measured value;
simulation runs independently using its preset. `analyze` has separate kernel
and request E2E passes:

```text
profile.yaml ─────── alignment profile ──────────────→ profile/
timing_predict.yaml ─ alignment timing-predict ──────→ timing_predict/   (reads simulation.yaml preset)
analyze_kernel.yaml ─ alignment analyze (kernel-align)→ analysis_kernel/  (emits recommended_gpu_time_multiplier)
simulation.yaml ──── alignment sim ──────────────────→ simulation/        (uses explicit worker settings)
analyze_e2e.yaml ─── alignment analyze (e2e-align) ──→ analysis_e2e/      (consumes the completed sim)
```

No phase implicitly launches the next one. YAML and JSON are both accepted.

## Observed-Conditioned Workload Inputs

For an independent CSV workload, explicitly prepare per-request acceptance
probabilities from its complete `workload_metrics` pass:

```bash
uv run python -m launcher alignment prepare-workload \
  --source-trace logs/<experiment>/trace.csv \
  --profile-dir logs/<experiment>/profile_workload \
  --output-trace logs/<experiment>/trace_observed.csv \
  --draft-tokens 5 --missing-acceptance run-aggregate \
  --request-id-prefix independent_
```

Depth and missing-sample policy are required. `error` rejects any unobserved
conditional probability; `run-aggregate` uses observed counts pooled across
this same request population, and still rejects positions with no evidence.
The ID prefix is explicit (default empty), not inferred from model names.
The command validates request IDs, declared arrivals, lengths and successful
completion before writing a new trace and `.manifest.json`. Other CSV columns
are preserved; existing output files are refused. The manifest records source
hashes, fallback positions and `predictive_alignment: false`. These inputs
condition on observations; they do not replay scheduling or individual random
outcomes and are not independent predictions.

Select the generated trace explicitly in the simulation preset. This command
never edits worker settings, KV capacity, timing multipliers or analysis paths.

Campaign `extract`/`compare` uses the E2E analysis manifest to audit independent
CSV request identities, lengths and completion against `request_slo.parquet`.
Failed identity checks make a case unavailable. Legacy reports without a manifest
and other workload formats retain count checks and explicitly report identity
audit unavailability. Timing statistics continue to come from Analyzer reports;
the audit does not pair latency samples or recompute TTFT/TPOT.

Set `workload.warmup: true` to warm all input shapes before measurement.
Independent warmup requests cap output at 32 tokens and use saturated arrivals;
the measured workload retains its original output lengths and arrival policy.
This requires vLLM with `server.enable_server_load_tracking: true`; NSYS passes
must use `cuda_profiler_api`. The launcher enables `VLLM_SERVER_DEV_MODE=1` for
the cache management endpoint. Req-frontend drains the warmup and resets prefix
caching, then hands control to the launcher before submitting measured requests.
Warmup records stay in separate frontend files. The complete server log remains
raw evidence; its persisted measurement byte offset produces a separate
measurement log for iteration, request and popularity extraction, including resume.
Acceptance counter snapshots and the capture timer start at this same boundary.

`simulation.yaml` remains an ordinary ServingStudio Sim preset. Paths in the other configs
are resolved relative to the declaring config file.

## Ownership

```text
alignment/
  runner.py                 measured profile controller
  load_generator/           thin req-frontend invocation adapter
  profiler/                 vLLM/SGLang lifecycle and NSYS capture
  nsys/                     shared NSYS evidence; serving iteration normalization
  rocm/                     offline ROCm captures -> the same normalized files
  timing_predict_input/     measured iteration → generic predictor inputs

launcher/
  alignment.py              phase commands and cross-stage orchestration
  alignment_config.py       strict phase YAML/JSON schemas and path resolution

analyzer/
  rust + python             comparison, statistics, payloads, and plots
```

`alignment/timing_predict_input` does not parse phase configs or launch the
predictor. It receives resolved artifacts from the launcher and writes only
timing-predict inputs. The analyze launcher alone creates
`analysis/alignment_manifest.json`.

For Spec5, a decode-lifecycle request may recompute context after preemption.
Schema-v4 rows with matching per-request geometry, no drafted/accepted candidates,
and query width above the backend's `1 + draft_tokens` decode threshold lower to
prefill chunk pairs. The original observation stays intact and all query tokens
remain in the predicted workload. Missing evidence or unsupported short verification
widths still fail validation.

The records keep every verify's own width, but the speculative archs price one width,
`1 + draft_tokens`. A capture whose engine sizes each verify by confidence (SGLang's
`SGLANG_RAGGED_VERIFY_MODE=compact` with a cost table) therefore records correctly and
is refused at the timing-predict input. Capture with uniform verifies to predict it.

`alignment/nsys/evidence.py` owns framework-neutral process attribution, NVTX
ranges, CUDA runtime correlation, kernel classification, and interval arithmetic.
The serving-specific `alignment/nsys/parse.py` builds iteration semantics on top
of that shared evidence rather than maintaining a second parser.

## ROCm captures

`parse-rocm` turns captures that already exist into the files `parse` writes
(`parsed.json`, `parsed.kernels.parquet`, `kernel_sequences.json`). Labeling and
kernel-align then run unchanged. No phase command takes a ROCm capture.

```bash
uv run python -m alignment parse-rocm --captures rank0.db rank1.db rank2.db rank3.db \
  --metrics iterations.jsonl --output parsed.json --sequences-output kernel_sequences.json
```

It reads rocprofv3 `rocpd` databases (schema 3) and PyTorch profiler traces, one
file per tensor-parallel rank in rank order. Data-parallel captures are refused.

- **Iterations.** A kernel belongs to the iteration it was launched in, whenever it
  ran. The capture needs `vllm_iteration(N): phase` host ranges together with the
  HIP API calls, or a `vibesim_sentinel` kernel launched before each forward with
  `N + 1` work-groups along y. A PyTorch trace without the launch grid (ROCm 6.2)
  numbers its sentinel iterations from 0 and cannot be joined with `--metrics`.
- **Recording with rocprofv3.** For host ranges use `--kernel-trace
  --marker-trace --hip-runtime-trace --output-format rocpd`. Do not use
  `--hip-trace`: it also records the HIP compiler API, and importing torch alone
  adds about 108,000 `__hipRegisterFunction` regions. A small torch script gave a
  220 MB database that way, a similar one about 14 MB with `--hip-runtime-trace`.
- **Ranges or sentinels.** `torch.cuda.nvtx` ranges were recorded with torch 2.10
  and the rocprofv3 of ROCm 7.1.0. PR #69 reports none recorded in a torch process
  with ROCm 7.2 and rocprofv3 1.3.2. If a capture has no ranges, use the sentinel;
  it needs only `--kernel-trace`.
- **What is left out.** The command prints, and `captures` in `parsed.json` keeps,
  how many dispatches fell in no iteration and why, and the copies and fills
  recorded as memory operations instead of kernels. An iteration in which some rank
  has no kernels or other phases than its peers is left out and named, and so is the
  one before a gap in the sentinel numbers. It is an error if none remains. Module
  loads are not read, so the `jit_*` fields are absent; the analyzer shows them as 0.
- **The last sentinel iteration is kept but may be incomplete.** No later sentinel
  closes it, so it holds whatever ran until the capture stopped. The command prints
  that it runs to the end of the capture; do not read it as a complete measurement.
- **Time axis.** Several ranks must state one shared clock: the same rocpd
  `machine_id`, or the same Kineto `baseTimeNanoseconds`. The command refuses ranks
  whose iterations do not overlap in time and warns when collectives do not. It
  cannot tell whether every rank of the engine was given.
- **Not supported.** HIP graphs in PyTorch traces, where one call launches many
  kernels; several nodes; one process driving several GPUs.

The tests read one real PyTorch trace (MI250). Everything else in them is
constructed, including every rocpd database, iteration marker and multi-rank
case. By hand, the readers were also checked on real MI210 captures with iteration
markers (rocprofv3 of ROCm 7.1.0, 7.2.0 and 10.2, and a PyTorch 2.10 trace), and the
rocpd reader on public MI300X captures without markers
(`tests/fixtures/rocm/README.md`). Captures with markers from an MI300X, several
ranks or a serving run have not been read yet.

## Phase configs

Keep the config files beside each other in one dated experiment directory.

### `simulation.yaml`

This is the normal simulation preset. Its output remains `io.log_dir`:

```yaml
deployment: unified
workload:
  trace_files: [trace/requests.csv]
  input_file_format: text-generation-independent
  arrival_mode: trace_timed
io:
  log_dir: logs/<experiment>/simulation
pools: ...
```

### `profile.yaml`

This file owns only the real serving-engine/req-frontend/NSYS run:

```yaml
schema_version: 1
name: llama3_8b
log_dir: ./profile
gpu: NVIDIA H200
cuda_visible_devices: "0"
engine: vllm
fork_python: ../../reference_engines/vllm/src/.venv/bin/python

server:
  model_path: meta-llama/Meta-Llama-3-8B
  tp_size: 1
nsys:
  # Or export NSYS_BIN with the exact executable path before launching.
  executable: /path/to/nsys
  capture_mode: cuda_profiler_api
workload:
  frontend:
    type: independent
    path: ../../trace/requests.csv
  # Optional; defaults to the OpenAI-compatible completions protocol.
  # `vllm_tokens` selects vLLM's native token-in/token-out endpoint and makes
  # the launcher add `--tokens-only` to the paired server automatically.
  backend:
    type: vllm_tokens
  text_file: ../../trace/prompts.txt
  tokenizer: meta-llama/Meta-Llama-3-8B
  max_concurrency: 64
```

An expert-popularity pass must add both independent topology facts to that
YAML. For example, pure TP with four ranks and unsharded experts is:

```yaml
profile_kind: expert_popularity
server:
  model_path: nvidia/GLM-5.2-NVFP4
  tp_size: 4
  dp_size: 1
  expert_parallel_size: 1
  expert_count_reduction_group_size: 4
```

Do not copy these numbers by engine name: state the actual sharding and
expert-count synchronization groups of the deployment being captured.

A `token_corpus` pass on vLLM with `--enable-expert-parallel` and more than one
rank also takes EPLB's expert-load stream, so it states the same two facts and
produces the marginal alongside the corpus. Without expert parallelism there is
no stream and no topology to state: a corpus records logical expert ids, so the
pass produces routes alone. A model that does not implement EPLB opts out with
`--no-enable-eplb` in `server.extra_args` and likewise records routes alone.

Set `engine: sglang` to use the instrumented SGLang instead. Its default host
environment path is
`reference_engines/sglang/src/python/.venv-sglang/bin/python`, so
`fork_python` may be omitted after that environment has been built. Both
engines are an upstream commit plus patches (`reference_engines/README.md`);
materialize a host source tree with `just ref materialize vllm` (or `sglang`).
See `alignment/profiler/README.md` for the environment setup commands, or
capture in the engine's image ("In-image capture") with no host environment.

A session frontend selects a canonical `session-execution-v2` trace, whose
prefix/new-input split per row is already materialized:

```yaml
workload:
  frontend:
    type: session
    path: ../../trace/execution.csv
  backend:
    type: vllm_tokens
```

There is no context-policy setting. Which split the file carries — the source's
own reported one (`trace-reported`) or the longest prefix the conversation can
really supply (`monotonic`) — is chosen once when the trace is generated, and is
recorded in the `.manifest.json` beside it. Read that manifest before quoting a
cache number. To ask the other question, generate the other trace:

```bash
cargo run --release --manifest-path replay/Cargo.toml --bin tracegen -- \
  coding-session --source raw_sessions.csv --policy monotonic \
  --out trace/execution.csv
```

Both backends carry the model's real output token IDs forward. With `openai`
req-frontend requests vLLM's `return_token_ids` extension; with `vllm_tokens` token
output is native and server-side detokenization is disabled. A server that
supplies neither leaves continuation to re-encoded output text, which is not
guaranteed to reproduce the ids the server cached — prefer `vllm_tokens` when a
prefix-cache number matters.

For MoE alignment, profiling may use four explicit passes with identical model,
topology, backend, and workload settings:

- `profile_kind: token_corpus` runs the selected engine without NSYS and writes
  the experts every accepted token routed to, layer by layer, as
  `token_corpus/{manifest,routes.u16,provenance}.json` — the artifact the
  simulator's `routing: corpus` samples. It is the preferred MoE demand source:
  a marginal can only be resampled independently and a verify block is not
  independent. The runner appends the server flags the pass cannot work without,
  so no operator flag is required.
- `profile_kind: expert_popularity` runs the same way and reduces the run to
  `expert_popularity.json`, aggregated logical expert counts/probabilities by
  layer. It is DEPRECATED in favour of `token_corpus`, which also writes this
  file when the topology is declared. Every such YAML must state
  `server.expert_parallel_size` and
  `server.expert_count_reduction_group_size`; neither value is inferred from
  `engine`, `tp_size`, or `dp_size`. Both passes exclude their synchronization
  and D2H logging overhead from timing evidence.
- `profile_kind: nsys` (default) is the ordinary timing/segment capture consumed
  by timing-predict and alignment analysis. It must disable popularity logging.
- `profile_kind: workload_metrics` runs the instrumented vLLM server without
  NSYS or popularity logging. It records the complete structured scheduler
  timeline and per-request timing without profiler capture/flush pauses. Use
  this pass for full-run batch composition and observed iteration-time analysis;
  keep the bounded NSYS pass as kernel/segment evidence.

### Passes that share a server

A server start costs minutes, so one server captures every pass that needs the
same one: `alignment profile <config> <config> ...` takes several, and refuses a
set that needs different servers. `alignment/profiler/server_session.py` decides:
equal engine, GPUs, server settings, backend arguments, prewarm and nsys launch
options. Traces and capture windows may differ, and a workload pass may run on a
server that is under nsys (`alignment/profiler/README.md` has the measurement).
Routing passes, which turn the timing instrumentation off, share only with each
other. A `full` or `nvtx` nsys capture and a multi-node server run alone,
and so does a pass whose server cannot be seen to drain (`idle.enabled: false`, or vLLM
without `enable_server_load_tracking`).

The passes run in turn, the ones that time the engine first and the nsys passes
last. Before each one the server must be idle and its prefix cache reset, and an
engine that refuses the reset fails the pass. Each pass keeps its own server log (the
start-up lines and its own span) and its own result files, so everything after
the capture reads it as if it had had the server to itself. A pass that fails
costs only itself while the server lives, is seen to drain, and owes no nsys
report; otherwise the passes after it do not run. The command then exits 1 and
`session/server.log` in the first pass's directory holds the whole log.

A capture has two steps. The first needs the GPUs and ends when the server is
gone; a pass whose raw evidence is complete has a `capture.json` that says so, and
one whose capture did not finish cannot be finished from older files. The second
(`--resume`) extracts the records, converts nsys's raw `.qdstrm` into the
`.nsys-rep`, exports and parses it, and writes
`profile_result.json`, on a CPU. `alignment profile` runs both; with
`--capture-only` it stops after the first, so that a GPU job can end there. A
multi-node capture still exports and merges its nodes' reports in the first step.

`server.dp_size` is explicit. The visible device population is
`server.tp_size * server.dp_size`; with expert parallel enabled, the EP group is
formed by vLLM from those parallel ranks. Do not hide DP in `extra_args` because
the device/rank population is part of artifact provenance.

The NSYS pass writes the replay log, server log, NSYS report/SQLite,
`parsed.json` with its kernel rows in the sibling `parsed.kernels.parquet`
(schema 6; `alignment/nsys/parsed_io.py` owns the layout and `read_parsed`
reads any schema), the folded label-ready `kernel_sequences.json`, the
structured scheduler timeline in `vllm/<name>_metrics.jsonl`, and
`profile_result.json` beneath `profile/`. With `nsys.capture_duration_seconds`
the replay ends when the window closes (`drive_summary.replay_outcome:
stopped`), so that timeline covers the window, not the whole trace.

Request timings come from the `workload_metrics` pass alone.
`profile_result.replay_result` identifies its req-frontend per-request JSONL used
later for client-observed E2E comparison, and
`profile_result.request_timings_jsonl` the engine-core TTFT/TPOT records
(`vllm/<name>_request_timings.jsonl`). The routing passes write their replay/server logs
and their own `profile_result.json`; `token_corpus` adds `routed_experts/` (one
`.npy` per replayed request) and the packed `token_corpus/`, and both add the
raw expert-load JSONL and aggregated `expert_popularity.json` whenever the pass
takes EPLB's expert-load stream (`ProfileConfig.captures_expert_load`). They
deliberately emit no request-timing artifact because the shared profiling
instrumentation is disabled for them. No pass here has timing-predict or
analysis fields.

### Expert-popularity artifact contract

Role-selected vLLM captures write schema v4, including separate target and draft
artifacts, described by
[`expert_popularity_v4.schema.json`](schema/expert_popularity_v4.schema.json).
Other captures retain schema v3, formally described by
[`alignment/schema/expert_popularity_v3.schema.json`](schema/expert_popularity_v3.schema.json).
The authoritative tensor is `counts_by_layer[layer][logical_expert]`; each value
is a nonnegative count of routed token-expert assignments, so one input token
normally contributes `experts_per_token` assignments per MoE layer. Derived
probability and all-layer vectors must agree with that tensor.

The artifact also pins `num_moe_layers`, `num_logical_experts`,
`expert_parallel_size`, `experts_per_rank`, `experts_per_token`, and the captured
EPLB-step range. `expert_partitioning.kind = contiguous_logical_expert_ids` with
`layout = rank_major` names the simulator projection explicitly: logical expert
ids `[rank * experts_per_rank, (rank + 1) * experts_per_rank)` form one EP-rank
shard before rank/expert identities are canonicalized. It is a modeling
partition, not a claim about a potentially rearranged physical EPLB placement.
The summary's `model` is a portable checkpoint identity: Hugging Face cache
paths are recovered as `organization/name`, while other absolute paths use the
model directory name. The raw expert-load JSONL retains the exact engine path.

The raw JSONL retains every canonical record: for engines that repeat one
scheduler event on every TP rank, that is TP0's copy in each DP group. The
aggregate admits only records whose per-layer assignment count is within
`max_tokens_per_step * reduction_group_size * experts_per_token`; this excludes
an initial record that flushes accumulated server warmup work. The reduction
population is distinct from expert sharding. The YAML is authoritative for
both: a typical vLLM EP run states the same size for both fields, while an
SGLang pure-TP run states expert degree 1 and a count-reduction group equal to
its TP group. These are examples, not engine defaults. The summary records the
raw, accepted, and discarded record counts and the discarded EPLB steps, so
this filtering is auditable rather than implicit.

For schema v4, aggregation first selects the model role and exact monotonic
replay window. The ceiling additionally multiplies by `max_forwards_per_step`
so repeated draft forwards are retained. Target and draft are written to
`expert_popularity.json` and `draft_expert_popularity.json`, the latter only
when the drafter has experts to log (an n-gram drafter has none); replay counter
deltas are recorded separately in `spec_decode_metrics.json`.

The Rust consumer treats v2-v4 as closed contracts and rejects unknown fields,
role mismatches or cross-field inconsistencies. Historical schemas remain
readable. Instrumented vLLM raw schema v3 adds `model_role`,
`max_forwards_per_step` and `observed_monotonic_ns` alongside
`expert_parallel_size` and `experts_per_token` from the running EPLB state;
the summary extractor verifies the recorded expert degree against YAML and
checks that these values remain constant across the capture. The count-reduction
group exists only in YAML because the raw record does not report it.

### `timing_predict.yaml`

After inspecting `profile/parsed.json`, select an explicit tagged input builder:

```yaml
schema_version: 1
simulation_preset: ./simulation.yaml
profile_log_dir: ./profile
log_dir: ./timing_predict
input_builder:
  type: vllm_text
  measured_phase: forward
  group_assignment: single
```

For chain speculative verification, select the input contract explicitly:

```yaml
input_builder:
  type: speculative_engine_text
  draft_tokens: 5
  measured_phase: forward
  group_assignment: single
```

`draft_tokens` is required and must match the preset's explicit
`arch.draft_tokens`. The builder never infers speculative semantics from an
architecture name or assumes a draft depth. Existing speculative configs using
`engine_text` must select `speculative_engine_text` before rebuilding inputs;
ordinary `engine_text` and its legacy `vllm_text` alias remain unchanged.

Timing prediction is kernel-only, so it reads the simulation **preset**
(`simulation_preset`), not a completed run — it takes the gpu, arch, and backend
policy from `simulation.yaml`, normalized as `launcher sim` normalizes it
(`backends_file` folded in, schema defaults such as `fp8` filled). This lets it
run independently of the simulation. The
builder writes `timing_predict_cases.json`, `timing_predict_case_map.json`,
`timing_predict_config.json`, and `timing_predict_input_manifest.json`, then the
launcher invokes the generic timing-predict command. The generated predictor
config re-nests the preset's flat `"pool/role": [...]` backend policy into
`{pool: {role: [...]}}` along with its arch and GPU, so iteration prediction
rebuilds the same CostTree the simulation will use instead of reverting to the
model's default best-of-N candidates. Future multimodal/sharded builders are
sibling tagged variants with their own required fields; no sparse all-purpose
record is used.

This phase compares the preset and profile source traces. A mismatch emits a
warning and continues. It never reads embedded kernel labels or writes
`analysis/`.

### `analyze_kernel.yaml` and `analyze_e2e.yaml`

`analyze` splits into two semantic passes selected purely by which subjects are
enabled — there is no new flag:

- **kernel-align** (`iteration.enabled`) — measured↔predicted per-kernel/iteration
  cost accuracy. It needs no completed simulation, so `simulation_log_dir` is
  omitted. It emits `recommended_gpu_time_multiplier` into
  `reports/alignment_iteration_report.json`.
- **e2e-align** (`workload.enabled` / `e2e.enabled`) — both read the completed DES
  simulation (cost_log / request_slo), so `simulation_log_dir` is required and
  points at the sim that already baked in the multiplier.

After timing prediction, copy the folded inventory and label every stored kernel
occurrence. Repeat-body labels apply to every exact expansion:

```bash
cp profile/kernel_sequences.json kernel_sequences_labeled.json
```

Every occurrence must carry either `{"label": {"status": "unmapped"}}` or a
complete mapped label with `operation`, `type`, `role`, and a non-empty
`simulated_slots` list. One measured operation may own multiple simulated leaf
slots. The analyzer counts its measured kernels once and attributes selected
simulated leaves through the exact CostTree: `Sum` forwards every child,
`Scale` multiplies its child, and `Max` forwards only its critical child (an
exact tie deterministically selects the first child). Therefore per-operation
and per-kernel simulated segments add up to `total_time_ms`; raw folded leaf
workload remains a separate mapping-coverage audit field. Conversely one
simulated slot may be owned by several operations (a fused aggregate boundary
and an unfused split boundary sharing one `tp_allreduce` slot); the analyzer
resolves the per-iteration owner from the operations present. One *operation*
still keeps a single consistent `type`/`role`/`simulated_slots`.
The labeled JSON is the only mapping source; there is no separate mapping YAML.

An unmapped collective can declare `cross_rank: synchronizing` and a non-empty
`collective` identity. This reviewed identity joins occurrences across rank
sequences before arrival-wait subtraction; it does not claim any simulated slot
or contribute to mapped coverage. Rules express this with `status: unmapped`,
`operation` as the collective identity, and no slot/type/role fields. Match by
phase and source-backed neighbors as for mapped operations. Unidentified
unmapped rows remain separate; names alone never imply a cross-rank join.
The report preserves raw residency mapping coverage and separately exposes
`measured_critical_path_fraction`, whose denominator is the barrier critical
path used by the timing comparison.

```json
{
  "label": {
    "status": "mapped",
    "operation": "layer.attention",
    "type": "attention",
    "role": "attention main and combine",
    "simulated_slots": [
      "unified.attn.main",
      "unified.attn.combine"
    ]
  }
}
```

```yaml
# analyze_kernel.yaml — kernel-align; no simulation needed
schema_version: 1
profile_log_dir: ./profile
timing_predict_log_dir: ./timing_predict
log_dir: ./analysis_kernel
iteration:
  enabled: true
  labeled_kernel_sequences_file: ./kernel_sequences_labeled.json
```

```yaml
# analyze_e2e.yaml — e2e-align; consumes the completed sim
schema_version: 1
simulation_log_dir: ./simulation
workload_profile_log_dir: ./profile_workload_metrics
log_dir: ./analysis_e2e
workload:
  enabled: true
e2e:
  enabled: true
  throughput_bins: 20
```

One analyze config is exactly one phase: enable `iteration` (kernel-align) or
`workload`/`e2e` (e2e-align), never both — the two write distinct typed manifests
and mixing them is rejected. Every subject defaults to disabled, so a phase is
opted into by naming only its block; `simulation_log_dir` is required only for
the e2e-align phase. Kernel alignment requires `profile_log_dir` pointing at
the NSYS capture. Workload/E2E alignment instead requires
`workload_profile_log_dir` pointing at the full `profile_kind:
workload_metrics` run; it consumes neither NSYS nor timing-predict output.
Workload
analysis plots each side against its recorded iteration ids and emits fine-grained
prefill-token, decode-batch-size, scheduled-KV-workload, and actual iteration-cycle
series. It also plots decode batch size against each side's independently
normalized elapsed time. The workload subject reads the complete structured
metrics stream. New captures record req-frontend's start/end in the same host
monotonic clock as schema-v2 EngineCore records, so startup and prefix-cache
preflight iterations are filtered without an NSYS anchor. Adjacent EngineCore
starts define the full cadence, while start-to-end retains the historical
observed result-wait/sampling duration. Simulation cycle time is one actual
`wall_start_ms` to the next, so it already includes the worker's
`gpu_time_multiplier`, tick quantization, and scheduler gaps. The kernel-align
GPU cycle remains the separate NSYS first-kernel-to-next-first-kernel quantity.
Scheduled KV
workload is `sum(decode_kv_lens) + sum(prefill_prefix_len +
prefill_append_len)`. It is deliberately not resident KV-pool occupancy. A
labeled folded inventory is required only when iteration analysis is enabled.
The launcher validates and snapshots it into `analysis/`; the analyzer
losslessly expands all captured phases, validates names/categories against
`parsed.json`, and validates mapped slots against the timing-predict cost
manifest.

E2E analysis writes two distinct TTFT overlays: req-frontend client-observed TTFT vs
simulator TTFT, and vLLM engine-core queued-to-first-output TTFT vs the same
simulator TTFT. For replay schema v4 and later, client TTFT uses the first token-ID event
(with an explicit first-text fallback population), while client TPOT uses the
first-to-last token-ID delivery span divided by tokens delivered after the first
event. vLLM EngineCore first-output-to-last-output TPOT remains a separate
overlay against simulator TPOT, followed by client E2E. Schema-v1/v2 replay
artifacts retain their legacy completion-amortized TPOT interpretation. Each
measured/simulated pair is compared as independent distributions; no per-request
latency ratio is computed. Request ids only audit whether either side lost
requests, which matters when the two schedulers execute simultaneous arrivals in
different orders.
Throughput compares the real client-completion rate with simulated completion
rate. The measured span runs from req-frontend's earliest post/submit through
its latest completion; the simulated span runs from earliest arrival through
latest simulated completion. Neither rate consults NSYS or invents a
per-token server timeline.
An older profile captured before engine-core request timing instrumentation can
still provide client TTFT, TPOT, E2E, and throughput analysis: its manifest
records `request_timings_result: null`, the report marks server TTFT/TPOT
unavailable, and no server plots are rendered. A schema-v1 request-timing file
continues to provide server TTFT while server TPOT is unavailable. Missing timing
data is never reconstructed or substituted from client measurements.

## Commands

```bash
uv run python -m launcher alignment profile logs/<experiment>/profile.yaml [--runtime image]
uv run python -m launcher alignment timing-predict logs/<experiment>/timing_predict.yaml
uv run python -m launcher alignment analyze logs/<experiment>/analyze_kernel.yaml
uv run python -m launcher alignment sim logs/<experiment>/simulation.yaml
uv run python -m launcher alignment analyze logs/<experiment>/analyze_e2e.yaml
```

### In-image capture

`alignment profile <profile.yaml>` (`--runtime image`, the default) runs the capture inside
the engine's image, `vllm` or `sglang` (`reference_engines/README.md`; the same
image runs the engine's L1 kernels), instead of on a host venv and the host's
Nsight Systems. The image fixes everything that decides what is measured: the
engine's official image pinned by digest with our patches applied to the
engine it installs, every FlashInfer cubin and its AOT JIT cache, Nsight Systems
2025.5.2 (the apt package, at the same `/opt/nvidia/...` path as the hosts), the
req-frontend `session_runner` at its gitlink, and the capture runner's own
interpreter. This checkout's `alignment/` (minus its submodule), `launcher/`,
`profiling/`, `gpu/` and `reference_engines/` are overlaid read-only, so a code
change needs no rebuild. The vLLM server runs `/usr/bin/python3` (the official
image's install) and the SGLang server `/opt/sglang/bin/python`; the config's
`python_runtime` contract is checked against that interpreter as on a host, and
with `--network none` a wheel the image lacks is refused, not installed.
`alignment/image_runtime.py` owns the mapping:

| Container path | Mount | Holds |
| --- | --- | --- |
| `/models/` | ro | the Hugging Face hub directory of each checkpoint the config names (`server.model_path`, `workload.tokenizer`, paths inside `server.extra_args`), whole: a repo's `blobs/` may link on into a shared store beside it (`<hub>/blobs/xx/<sha>`). Every file must resolve inside it through relative links, or the pass is refused before launch |
| `/work/<k>/profile.yaml`, `/work/<k>/trace.csv`, `/work/<k>/text_corpus` | ro, one file each | pass k of the server in container paths, its trace, its text corpus; a file two passes read is mounted once |
| `/out/<k>` | rw | pass k's `log_dir` |
| `/cache` | rw | `HOME=/cache/home`: FlashInfer, Triton, Inductor, vLLM, DeepGEMM caches and the warm-caches manifests, one directory per engine, official base and GPU architecture (`VIBESIM_PROFILE_CACHE_DIR`, default `~/.cache/vibesim-profiler`; `reference_engines/README.md#persistent-caches`) |

The host keeps what belongs to the machine: the Slurm allocation, which GPUs
(the config's `cuda_visible_devices`, passed to the container by UUID and
renumbered from 0 inside), and the outputs. The container runs with
`--network none` (nothing is downloaded at run time), `--ipc host`, unlimited
memlock and IMEX channel 0 (the MNNVL all-reduce workspace uses fabric handles),
as root under a rootless runtime (where root is the caller; any other uid writes
files the caller cannot touch) and as the caller's uid otherwise. Before the
server starts, every capture, host or image, writes `capture_facts.json`: GPU
model/UUID/bus id/driver/clocks/power limit, `nvidia-smi topo -m`, NVLink status,
fabric-handle and switch-multicast support per device, IMEX channel, memlock,
`/dev/shm`, `perf_event_paranoid`, and the image manifest. It refuses to start
when the devices contradict the config's `gpu` or `gpu_count` (`dp_size * tp_size` times the PP and, for vLLM, prefill-CP sizes in `extra_args`).

An image capture does not tune kernels: before the container starts, the host
requires the manifest `just ref warm-caches <engine> <profile.yaml>` wrote for
this deployment (`alignment/warm_caches.py`) and fails at once without one;
`--allow-autotune` (also on `alignment-campaign run`) lets a capture tune
instead. An engine that still starts a tactic search stops with
`VIBESIM_AUTOTUNE_FORBIDDEN`, and the pass fails naming it
(`reference_engines/README.md#autotuning`).

The container only captures. The host then finishes each pass from its files,
reading container paths through the map in `container_run.json`, and exports the
NSYS report with the configured `nsys.executable`; `timing-predict`, `analyze`
and the campaign read an image capture exactly like a host one.
`container_run.json` records the image tag and id, the docker argv, the GPUs and the path map;
`profile.container.yaml` is the config the container ran. `--resume` always runs
on the host, from the capture's own files. A config with `driver_compat_lib_dir`
is refused, since the image brings its own CUDA user space. A `python_runtime`
package must already be in the image (the vLLM image has `nvtx==0.2.15`, the
SGLang image `nvtx==0.2.16`, and both FlashInfer 0.7.3): with no network, a
missing one fails before the server starts.

`prewarm` (optional, any runtime) sends requests that compile per-shape kernels
before measurement: after the server is ready and before the load generator
starts, one wave per length to every DP rank (vLLM's `X-data-parallel-rank`
header), random token ids from `seed`, `max_tokens` each. The lengths are the
workload's choice, for example the DSpark drafter's eager MXFP8 GEMM M buckets up
to the chunk size, each of which otherwise JIT-compiles a CuTe DSL kernel inside
the capture window. The results land in the drive summary's `prewarm`.

```yaml
prewarm:
  prompt_lengths: [28, 60, 124, 252, 508, 764, 1020, 1276, 1532, 1788, 2044, 34000]
  max_tokens: 4
```

Kernel-align writes two complementary comparison views. The existing
`total_iteration` distributions retain the unweighted mean and percentiles of
per-iteration relative error. The `comparison` object adds duration-weighted
totals for `all` and each observed stage:

- signed error: `Σ(simulated_ms - measured_ms) / Σmeasured_ms`;
- absolute error: `Σ|simulated_ms - measured_ms| / Σmeasured_ms`.

`operations` uses the same totals and is ordered by descending absolute-error
milliseconds. These rows join by semantic operation because measured CUDA
kernels and simulated L1 slots are not generally one-to-one. The detailed
physical rows remain in `payloads/alignment_iteration_breakdowns.<sha256>.jsonl.zst`,
one zstd frame per iteration (see `analyzer/README.md`).

Compare two completed kernel-align results without reopening either capture:

```bash
uv run python -m launcher alignment compare \
  logs/<baseline>/analysis_kernel logs/<candidate>/analysis_kernel
```

Add `--json` for the complete machine-readable comparison or `--limit N` to
control the displayed operation rows. The command subtracts the aggregates
already emitted by Analyzer; it does not maintain a second metric formula.

Analyzer also serves one iteration directly, using the payload's byte-range
index rather than scanning the detail shard:

```text
/api/v1/alignments/{alignment_id}/subjects/iteration/iterations/{iteration_id}
```

That resource contains the iteration total, measured kernels, simulated slots,
and semantic-operation summary.

Simulation uses the preset's explicit `worker.gpu_time_multiplier` (default 1.0).
Kernel alignment reports a recommendation, but is not a simulation prerequisite
and cannot override the preset. When adopting a recommendation, record its source
and any cross-workload approximation in the experiment notes and set the value
in the preset before running.

A co-located worker (`whole_prompt`, `chunked_prefill`,
`speculative`) may also set `prefill_gpu_time_multiplier` (>= 1.0): iterations
that carry prefill tokens use it instead of `gpu_time_multiplier`,
which then applies to decode-only iterations. It is a calibration like the
main multiplier; the kernel-align pass does not recommend it, so record its
source with the value (see the GLM-5.3-Flash pack's variant `worker`).

Standalone NSYS normalization remains available as:

```bash
uv run python -m alignment parse --sqlite capture.sqlite --metrics metrics.jsonl \
  --iteration-start 24 --iteration-end 48 --output parsed.json
```

`--output parsed.json` also writes `parsed.kernels.parquet` beside it.

For concurrency diagnosis, parse only a bounded iteration window directly from
the SQLite export and decompose raw kernel residency into same-stream PDL
evidence, multi-stream overlap, and the exposed device busy union:

```bash
uv run python -m alignment overlap --sqlite capture.sqlite --metrics metrics.jsonl \
  --iteration-start 5354 --iteration-end 5354 --tp-size 4 --device 0 \
  --output overlap_diagnostics.json
```

The report includes overall, per-stage and per-iteration/device totals plus the
top 50 PDL kernel pairs (`--top-pairs 0` retains all). Every duplicate same-stream
nanosecond is attributed once, so the complete pair attribution sums exactly to
the same-stream reduction and `raw = busy_union + PDL + multistream` has a zero
residual. The checks state both returned and omitted pair totals when the display
is truncated. These are trace-union reductions, not predicted savings: a PDL
consumer can be resident while waiting in `griddepcontrol.wait`. Reclaimable time
requires an otherwise-identical PDL on/off measurement; do not copy these
reductions into the CostTree as discounts.

The duty-cycle correction is derived by the analyzer's kernel-align pass, not a
standalone command. It pools `Σ measured_gpu_cycle_ms / Σ measured_ms` over
iterations that have a next-iteration GPU cycle (a GPU cycle is one iteration's
first attributed kernel start to the next kernel-bearing iteration's first kernel
start on the same device; the terminal iteration per device is excluded). The
denominator is Check 1's barrier critical path (busy plus collective): the same
kernel quantity timing-predict models before the correction expands it to the observed
GPU cycle. `measured_busy_union_ms` remains separate audit evidence and is not
the denominator. Treat the factor as experiment-specific, never a GPU-wide
constant.

**One outlying iteration can carry the correction.** The multiplier is a single
constant baked into every simulated iteration, so a one-off host stall inside one
measured iteration propagates to all of them. On a 966-iteration Qwen3.6 capture,
one iteration held 1.77 s of GPU idle and supplied 41% of the whole correction.
The pass therefore screens each iteration's duty-cycle factor
(`measured_gpu_cycle_ms / measured_ms`) and drops it when the factor both exceeds
2.0 and is an Iglewicz-Hoaglin outlier (MAD modified z > 3.5) **within its own
stage**, over a stage of at least 8 iterations. Excluded iterations and their
evidence are listed in `meta.multiplier_excluded_iterations`; the rows keep their
own measured and simulated cycle, so the overview plot still shows the stall.

Both halves of that test earn their place. Stratifying by stage is required
because the factor is genuinely multi-modal: CUDA-graph decode iterations launch
the whole step at once and idle ~0.5 ms, while eager mixed iterations idle
~34 ms, so a pooled median makes every mixed iteration an outlier. The absolute
floor is required because a near-deterministic decode population has a MAD around
3e-4, which puts ordinary jitter at z in the hundreds.

The cause is deliberately not part of the test. The two iterations this screened
on its first capture failed for unrelated reasons — Triton JIT compilation, and a
caching-allocator miss that fell through to a synchronous 162 ms `cudaMalloc` —
so enumerating causes would have caught only the first. `alignment parse` does
record one cause as evidence: `jit_stall_ns` per iteration is the GPU idle inside
the gaps a `cuModuleLoad*` / `cuLibraryLoad*` call landed in, which is what a JIT
compile actually costs (the load call itself is microseconds and the Python
compilation before it appears in no CUDA API row). It explains an exclusion; it
never makes one.

## Check the launched kernels against a capture

`alignment.kernel_order` compares one captured step with the kernels the simulator's model lists for the same batch (`python -m launcher export`,
`launcher/README.md`). It finds a kernel the model lacks, one it launches too often, or one in the wrong place, before any time is compared.

```bash
uv run python -m alignment.kernel_order logs/<experiment>/simulation.yaml --parsed logs/<experiment>/profile/parsed.json
```

The batch comes from the capture. By default it checks the middle iteration of each kind of step in the capture; `--iterations 641,695` picks others.
`--device` picks the captured GPU, and `--rank` the rank of the program it runs, when that is not the device number. `--phases` names the
capture's phases to read; the first one gives the batch. It needs no GPU.

For each step it prints:

- **Kernels without a name**: a `kind/backend` that `alignment/kernel_names.yaml` does not list, or a launch whose candidate backends have different
  names. Pin the backend in the preset for the second.
- **Counts**. Each launch goes to at most one listed kernel whose name it fits, so that as many as possible have a partner. The line gives:
  - matched: listed kernels with a launch;
  - optional: launches of kernels the engine may leave out or repeat;
  - undecided: launches that only a repeated kernel (`* ` below) could take, where the capture does not say which op they belong to. On one
    stream a repeated kernel takes only launches between the paired kernels around it. On several streams, or when such a neighbour is
    missing, that place is not known;
  - not matched: listed kernels without a launch, launches beyond the listed number, and launches that no listed name fits. Each is printed by
    name with the ops that use it. `any elementwise` is too general to take a launch that a more telling listed name fits.
- **Order**, when the step ran on one CUDA stream: how many kernels pair up, then those listed but not in the engine, those in the engine but not
  listed, and those in another order. With several streams there is no single order and it is not compared.

The exit code is 0 when every kernel has a name, nothing is undecided and nothing is not matched. A difference in order does not change it. Most
engines also launch small kernels that a model leaves out, such as index arithmetic. They count as not matched, so read the list, not only the
exit code.

**Add a name.** `alignment/kernel_names.yaml` maps an L1 kind and backend to the CUDA kernels one launch stands for, in order, as regexes over the
kernel name:

```yaml
single_gemm:
  torch_linear: [gemm, '? splitKreduce']
```

`? ` marks a kernel the engine may leave out, `* ` one that it runs any number of times, such as once per request. A plain word such as `gemm` refers to an entry under `shared`. Take the names from the capture, and key
them by kind and backend, never by model. Tests: `tests/test_kernel_order.py`.

## Campaigns: one phase across many cases

A single alignment run is one workload. Validating a model means running a
*matrix* of them — enough operating points that a passing aggregate cannot hide a
broken regime. `launcher alignment-campaign` is the layer above the five phase
commands that drives such a matrix. It generates no evidence of its own: every
phase it invokes is one of the commands above, unchanged.

```bash
uv run python -m launcher alignment-campaign check   --pack presets/alignment/<pack>
uv run python -m launcher alignment-campaign render  --pack <> --host <> --out-root <>
uv run python -m launcher alignment-campaign run     --pack <> --out-root <> --phase <P>
uv run python -m launcher alignment-campaign label   --pack <> --run-dir <>
uv run python -m launcher alignment-campaign extract [--pack <>] --runs <dirs> --out <>
uv run python -m launcher alignment-campaign compare [--pack <>] --measured <>
```

**The batch axis is one phase across N cases, never one case across N phases.**
`run` takes `--phase P` and there is no `--all`. This is the same invariant as
"no phase implicitly launches the next one", read at matrix scale: fanning a
single phase out over fifteen cases automates keystrokes, while chaining phases
would remove the inspection point between them. Profile passes do not feed each
other, so `--phase` may be repeated to name several, which then share servers. Each case×phase carries its own
`.complete` marker, so a failure in labeling or analysis never costs a repeat of
the expensive capture that preceded it; re-running a completed phase requires an
explicit `--refresh`.

`--phase` names the artifact directory, and the four names below are fixed while
the profile passes come from the pack's `variants.<v>.profile_passes[].name` — a
model needing one pass, or three, adds no enum anywhere:

| `--phase` | config | artifacts | underlying command |
|---|---|---|---|
| *(per profile pass)* | `<name>.yaml` | `<name>/` | `alignment profile` |
| `timing_predict` | `timing_predict.yaml` | `timing_predict/` | `alignment timing-predict` |
| `analysis_kernel` | `analyze_kernel.yaml` | `analysis_kernel/` | `alignment analyze` |
| `simulation` | `simulation.yaml` | `simulation/` | `alignment sim` |
| `analysis_e2e` | `analyze_e2e.yaml` | `analysis_e2e/` | `alignment analyze` |

A **pack** is the matrix as data: `campaign.yaml` (cases and topology variants),
`acceptance.yaml` (tolerances, each exception carrying a written rationale),
`traces/`, `label_rules/`, and any measured routing input. Packs live in
`presets/alignment/<pack>/` because they are run inputs, not test data. Anything
that is true of a machine rather than of a workload — checkpoint snapshot, nsys
path, device roles, corpus — lives in `presets/alignment/hosts/*.yaml`, so the
same pack renders on a second box by swapping one file. See
`launcher/alignment_campaign/README.md` for the schemas.

Metric *formulas* belong to the engine (`launcher/alignment_campaign/metrics.py`,
branched by report `schema_version`) and metric *tolerances* belong to the pack.
`extract` therefore works without a pack at all: point `--runs` at a one-off run
directory to read its numbers by the same formulas. `--pack` adds the tolerance
policy, the recorded baseline, and `compare --record`.

## Current boundary

- one direct `deployment: unified` simulation target;
- one main group and one replica;
- one symmetric tensor-parallel vLLM replica; the visible CUDA-device count must
  equal `server.tp_size`, and the simulation arch must carry the same `tp_size`;
- `vllm_text/single` is the first input-builder variant;
- exact folded sequence positions and unmatched measured/simulated kernels remain explicit.

For tensor parallelism, every rank keeps its own normalized ranges. The folded
labeling inventory stores one representative sequence only after proving that
the ordered `(name, suggested_category)` sequence is identical on every device
for every phase/iteration. Ranks driven by one scheduler are paired by exact
iteration index and identical phase inventory; asynchronous host NVTX spans are
not a join key; TP peers whose phase inventory differs stay unpaired
(`unpaired_steps_by_device`). Independent data-parallel schedulers have
diverging counters: each numbers its own scheduled steps, and an idle rank runs
a dummy forward (no NVTX range, no scheduled work) to join its peers'
collectives. Every rank runs one forward per global step, so the parser joins
data-parallel ranks by the `forward_ordinal` their schema-5 metrics record
(`step_alignment.rule: forward_ordinal`). The steps are the union of the
forwards any rank ran with real work, so a forward the reference rank ran as a
dummy is still a step; a step's `iteration` is its forward ordinal,
`iteration_index_by_device` keeps each device's own index, and
`dummy_dp_ranks` names the ranks that ran it as a dummy (they fold no metrics
row, and timing-predict gives them an empty group). A rank that did real work
in a forward but has no window for it is an error between that device's first
and last captured forward, and outside them (the bounded capture cut the step)
the forward is dropped and counted in `step_alignment.incomplete_steps`. A
0-token step keeps its iteration index and the V1 runner still opens its
`preprocess` scope, but it runs no forward and writes no record: such a window
is skipped and counted in `zero_token_windows_by_device`. An
`--iteration-start/--iteration-end` window is the reference rank's iterations,
translated into the forwards they ran and applied to every rank. A
multi-device DP capture without ordinals, or one with no device-to-DP-rank
mapping, is refused ("predates forward ordinals"); measured time is never a
join key across schedulers. A single-device capture reports
`rule: single_device`. Analysis applies labels independently to
each rank, then reduces the iteration with the barrier model
(`doc/analyzer.md`): each run of synchronizing positions is a barrier costing
`max(end) - max(start)`, and each window between barriers is won by the rank
with the largest busy union in it. That path supplies the headline and the
duty-cycle denominator. The physical all-device busy union remains a separate
audit value.

## Concurrent CUDA streams: the track axis

A phase range is **N concurrent tracks**, one per CUDA stream, not one ordered
kernel list. Frameworks use side streams — vLLM's Qwen3-Next runs the shared
expert on its own stream during decode while the routed experts run on the main
one — and a single list of concurrent work asserts a serialization that never
happened. Three things follow, and schema 5 (`encoding: folded-v2`) makes all
three explicit.

**Order is decided once, in the parser.** `alignment/nsys/parse.py` serializes
each range track-major: tracks ordered by their first launch (ties on stream id,
never by stream id alone, which is an arbitrary driver-assigned integer), and
launch order preserved inside a track. Every consumer inherits that one order,
so `parsed.json` and `kernel_sequences.json` cannot drift — the drift is what
made the analyzer reject the inventory with a bare `name mismatch`. Ordering
across streams is otherwise jitter-dependent: exact-match folding forks a new
"unique" sequence on every flip, and one Qwen3.6 decode shape became 909 of them.

**Folding and labeling stop at a track edge.** `sequence.tracks[]` each hold
their own folded `program`; expansion concatenates them, so
`sequence_id:expanded_ordinal` still addresses the flat measured order and a
single-stream capture is one track with unchanged ordinals. `walk_kernels`
resets `after` / `after_name` / `before_name` at the boundary, because those
evidence keys mean "in the same execution stream" and there is no *before*
between two things that ran at once.

**Concurrency is unioned, not summed.** Each segment winner's launches are
unioned, which counts same-stream PDL and multi-stream overlap once. The removed
time is split exactly into `hidden_same_stream_ms` and `hidden_cross_stream_ms`
by which launch covered it. Every measured kernel row also reports its own
`overlap` with other launches on the same device (any, same-stream, other-stream),
and the timeline payload names the overlapping partners per launch.
A non-synchronizing launch that starts inside a collective on its own stream
(a PDL dependent parked on `griddepcontrol.wait` while its rank spins in the
all-reduce) has its start trimmed to that collective's end before the segment
race. The trimmed residency is `pdl_wait_under_collective_ms`: off the path, like
`collective_skew_ms`, so an early rank's wait cannot win a segment from the late
rank. Cross-stream overlap with a collective is real compute and is not trimmed.

**This is measurement, not a cost-model instruction.** It must not be turned into
a `CostNode::Max`: every `Max` in the simulator
is a cross-rank fan-out of *interchangeable replicas*, the analyzer forwards only
its critical child, and the optimality ladder's R2 rung folds `Max → mean` and
labels the gap "imbalance". Two different computations sharing one GPU are none
of those things — same-device overlap makes wall time ≥ max(children), not ≤ —
so the cost tree has a node of its own for it, `CostNode::Parallel`
(`simulator/kernel/COST_TREE.md`).

## Alignment execution status

The launcher checks each selected subject in the current `analyzer_timing.json`
after computation. A zero Analyzer process exit code is insufficient: a failed
or missing subject makes the alignment phase fail, and rendering does not run.
The interactive `alignment-timeline` payload has no separate PNG renderer.
