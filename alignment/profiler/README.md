# Serving-engine profiler setup

Alignment ground truth comes from instrumented **vLLM and SGLang**, kept as
reference engines (`reference_engines/README.md`): each is an upstream commit
and its official image (`reference_engines/<engine>/BASE`) plus our patches
(`reference_engines/<engine>/patches/`). Both emit indexed per-phase NVTX
scopes and the same versioned alignment records, so capture parsing and
downstream analysis stay shared.

A capture runs in the engine's image (`alignment/README.md`, "In-image
capture"), the same image its L1 kernels run in. A host capture runs the
engine from a materialized source tree instead:

```bash
just ref materialize vllm     # -> reference_engines/vllm/src
just ref materialize sglang   # -> reference_engines/sglang/src
```

## vLLM environment
The vLLM patches add `vllm_iteration(N): <phase>` NVTX scopes and a versioned
`VibeSimAlignmentIteration {json}` model-input record. It also emits one
`VibeSimAlignmentRequestTiming {json}` record when each request completes. The
MoE routing passes additionally emit `VibeSimAlignmentExpertLoad {json}` only
when EPLB balancedness logging is explicitly enabled — which the runner enables
for them, so no operator flag is required. Each record contains the EP-reduced
per-layer token counts mapped back to logical expert ids; the launcher
aggregates these into `expert_popularity.json`. A `token_corpus` pass also
returns the experts each token routed to on the response itself, which the load
generator persists per request. These passes run without NSYS and must be
separate from the timing pass because the reduction and D2H conversion are
deliberate measurement overhead. Each request-timing record contains both
first-token and decode-span timing.

Raw expert-load schema v3 adds model role, maximum forwards per engine step and
a monotonic observation timestamp. The extractor writes separate target/draft
schema-v4 popularity summaries within the replay window. Iteration schema v4
also records per-request query width, pre-forward KV, output progress and
drafted/accepted/emitted counts. Iteration schema v5 records every model
forward of the EngineCore loop, not only scheduled steps: a data-parallel rank
with no ready work still runs a dummy forward to join its peers' collectives,
and that forward now writes a record with `is_dummy: true`, a null
`iteration_index` and no work. Every record carries `forward_ordinal` (the
rank's forward count from 0, dummies included), its own `dp_rank` and
`max_forwards_in_flight` (vLLM's `max_concurrent_batches`: 1 without async
scheduling or PP, 2 with async scheduling, the PP size under PP, plus one
with the V2 runner's async scheduling). Each
forward syncs its batch across the DP ranks, so the k-th forward of every rank
is one global step; `alignment-workload` and Check 1 pair the ranks by that
ordinal. The dummy record is written by `EngineCore.execute_dummy_batch`, so DPEngineCoreProc's busy loop and the offline
`LLMEngine.step()` path record their dummies alike. A step with no scheduled
tokens runs no forward and takes no ordinal; it still takes an iteration index.
Extraction refuses a
duplicate `(dp_rank, forward_ordinal)` or, for a real record,
`(dp_rank, iteration_index)`; a dummy in a dp_size=1 capture; a missing rank;
and a gap in a rank's ordinals (each rank's run may start and end at a
different forward). A record's observed window is the EngineCore's CPU
observation, not the GPU forward. Explicit external IDs preserve client identity;
an apparent random suffix alone is not sufficient reason to strip client text.
These observations support alignment and acceptance diagnostics, not simulator
placement policy.

`output_tokens_before` is the scheduler's committed output count immediately
before consuming this batch's sampled output. Async scheduler cache counts can
include unconfirmed placeholders and must not supply this field. Queued work for
a retired request remains in the record with `request_finished_before: true`;
its committed count is `null` if the scheduler has already removed the request.
Such work contributes to raw verification totals, but cannot advance effective
client output when deriving per-request acceptance rates.

### The patches and their base

Each patch's commit message says what it adds: iteration records and phase
scopes, request and API timing, expert load, an MTP drafter's routes, and two
startup fixes. The base is the release v0.36.0. Every capture's `<name>_launch.json`
records the materialized tree's `head`, `branch` and `status_short` under
`fork_git` (a host capture) or the image manifest under `image` (an in-image
one).

To move to a newer upstream: `just ref bump-base vllm --commit SHA --image
REPO:TAG`, resolve any patch that no longer applies in the materialized tree,
`just ref export-patches vllm`, run the patches' focused tests, and run a GPU
capture through `alignment-campaign`.

### Host venv

`runner.py` defaults `fork_python` to `reference_engines/vllm/src/.venv/bin/python`;
override `fork_python` in the align config to point elsewhere.
Host captures are strongly discouraged (no autotune guard, no preflight); the
reference image is the default runtime. `materialize --force` and `bump-base`
refuse to replace a tree that holds this venv (or any untracked file): move it
out first.

The patches are Python-only (NVTX scopes + iteration metrics logging), so the
**precompiled fast path** works — no multi-hour CUDA compile. Name BASE's
upstream commit as the wheel commit explicitly; without it, vLLM's setup cannot
resolve the materialized branch and silently falls back to the latest nightly
wheel, which can be binary-incompatible:

```bash
just ref materialize vllm
cd reference_engines/vllm/src

# Archive any adopted environment first: installing over it does not prune
# stale dependencies from a different nightly/CUDA generation.
if [ -e .venv ]; then
  ENVIRONMENT_ARCHIVE=$(mktemp -d "$TMPDIR/vllm-venv-archive-XXXXXXXX")
  rmdir "$ENVIRONMENT_ARCHIVE"
  mv .venv "$ENVIRONMENT_ARCHIVE"
  echo "archived old vLLM environment at $ENVIRONMENT_ARCHIVE"
fi
uv venv --python 3.12 .venv

BASE_COMMIT=$(sed -n 's/^upstream_commit=//p' ../BASE)
if git diff --name-only "$BASE_COMMIT"..HEAD | grep -E '\.(c|cc|cpp|cu|cuh|h|hpp|rs)$'; then
  echo "the patches change native code; build vLLM from source" >&2
  exit 1
fi

# The patched Python over the base's precompiled CUDA-13 wheel.
VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_COMMIT="$BASE_COMMIT" \
  VLLM_PRECOMPILED_WHEEL_VARIANT=cu130 \
  uv pip install --python .venv/bin/python -e .

# VLLM's profiling-only NVTX scopes import this optional package when
# VLLM_NVTX_SCOPES_FOR_PROFILING=1.
uv pip install --python .venv/bin/python nvtx

# Sanity: the patched vLLM imports and exposes the instrumentation env var.
# (Call the venv directly: `uv run` inside this directory resolves vLLM's own
# pyproject instead.)
.venv/bin/python -c "import vllm, vllm.envs as e; print(vllm.__version__, hasattr(e, 'VLLM_NVTX_SCOPES_FOR_PROFILING'))"
```
Import success is not a CUDA-runtime qualification: an older driver can load the
cu130 extensions and still fail at their first PTX kernel with
`cudaErrorUnsupportedPtxVersion`. Verify that `vllm` and every required native
extension resolve under this tree, run `uv pip check`, and execute a small
production kernel from each CUDA toolchain used by the target model. If the host
driver is too old, set the profile's top-level `driver_compat_lib_dir` to an
unpacked matching NVIDIA `cuda-compat` directory containing `libcuda.so.1`; the
launcher scopes that library to the vLLM server and records it in launch
metadata. A local source build against the host CUDA toolkit is the other clean
option.
Before the probe, inspect `uv pip tree --python .venv/bin/python` for CUDA and
CUTLASS packages and run `uv pip check --python .venv/bin/python`. Recent vLLM
can intentionally resolve Torch cu12 together with CUDA-13 CUTLASS DSL/JIT
packages, so mixed CUDA generations alone do not prove a stale environment.
Recreate the environment when the consistency check fails, a distribution is
present at multiple versions, or a package is not reachable from the current
resolution. Select `driver_compat_lib_dir` for the highest CUDA/PTX generation
exercised by the actual model path. Record the resolved module paths and loaded
`libcuda.so.1` path with the alignment artifact; an import-only or tensor-only
probe is insufficient.

If the diff from `BASE_COMMIT` contains native source, or if
`VLLM_USE_PRECOMPILED` cannot resolve a wheel for that commit, fall back to a
from-source build (`uv pip install --python .venv/bin/python -e .` without the
flag) — this compiles CUDA kernels and takes much longer. Never use the latest
nightly, another checkout's `.so` files, or model-specific compatibility
switches as a fallback.

## SGLang environment

The SGLang patches emit `sglang_iteration(N): <phase>` and the same iteration,
request-timing, expert-load, and worker-device records consumed by the shared
pipeline. Their base is the SGLang nightly `9d547e19` (2026-11-08) and its
`lmsysorg/sglang:nightly-dev-cu13-20261108-9d547e19` image; the next bump
should move to a stable release. For a host capture, build the environment under
the materialized tree's `python/` directory, which is the default path selected
when `engine: sglang` and no `fork_python` override is supplied:

Expert-popularity topology is a YAML-only contract for every engine. An
`expert_popularity` profile must state both `server.expert_parallel_size` (the
expert-sharding degree) and `server.expert_count_reduction_group_size` (the rank
population already summed into one expert-count record), because the marginal
reduced over them is that pass's only product. The profiler never derives either
value from the engine name. For example, a current SGLang pure-TP run commonly
states 1 and `tp_size`, respectively; a current vLLM EP run commonly states its
EP size for both. Those are deployment facts to encode, not defaults in the
parser. A `token_corpus` profile states them wherever it takes the expert-load
stream (`ProfileConfig.captures_expert_load`: vLLM, `--enable-expert-parallel`,
more than one rank, and no `--no-enable-eplb`); elsewhere it records routes
alone, since a corpus holds logical expert ids and needs no topology.

```bash
just ref materialize sglang
cd reference_engines/sglang/src/python
uv venv --python 3.12 .venv-sglang
uv pip install --python .venv-sglang/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match -e .
uv run --python .venv-sglang/bin/python python -c \
  "import sglang; print(sglang.__version__, sglang.__file__)"
```

### The SGLang patches

The patches are the commits of `vibesim-alignment-20261108` on
https://github.com/serendipity-zk/sglang (upstream nightly `9d547e19`), and its
`ALIGNMENT.md` records what each carries. Earlier lines stay on the remote
because recorded captures name them: `vibesim-alignment-20261107` (main
`ba59064`) and `vibesim-alignment` on main `9d4be40` (2026-08-10, tag
`vibesim-alignment-base-449cb04a5`).

To move to a newer upstream: `just ref bump-base sglang --commit SHA --image
REPO:TAG`, resolve any patch that no longer applies in the materialized tree,
`just ref export-patches sglang`, run the patches' focused tests, and run a GPU
capture through `alignment-campaign`.

Every SGLang alignment profile must also declare its binary runtime contract.
The launcher owns this step; there is no separate warm-up command to remember.
It locks the selected venv, installs only missing exact-version wheels, rejects
an already-installed version conflict rather than replacing it, and verifies
the named files from wheel metadata without importing FlashInfer. The lock is
released before the server starts, so concurrent profiles serialize preparation
only and still run independently afterward. A satisfied environment performs no
package-index request and no refresh.

For the pinned CUDA 13 GLM-5.2 stack the campaign contract is:

```yaml
python_runtime:
  lock_timeout_seconds: 3600.0
  install_timeout_seconds: 1800.0
  packages:
    - name: nvtx
      version: 0.2.16
      index_url: https://pypi.org/simple
    - name: flashinfer-python
      version: 0.7.3
      index_url: https://pypi.org/simple
    - name: flashinfer-cubin
      version: 0.7.3
      index_url: https://flashinfer.ai/whl
    - name: flashinfer-jit-cache
      version: 0.7.3
      local_version: cu130
      index_url: https://flashinfer.ai/whl/cu130
    - name: flashinfer-jit-cache-sm100a
      version: 0.7.3
      local_version: cu130
      index_url: https://flashinfer.ai/whl/cu130
      required_files:
        - flashinfer_jit_cache/providers/sm100a/jit_cache/fp4_quantization_100/fp4_quantization_100.so
        - flashinfer_jit_cache/providers/sm100a/jit_cache/trtllm_comm/trtllm_comm.so
        - flashinfer_jit_cache/providers/sm100a/jit_cache/rope/rope.so
        - flashinfer_jit_cache/providers/sm100a/jit_cache/fmha_gen/fmha_gen.so
        - flashinfer_jit_cache/providers/sm100a/jit_cache/fused_moe_trtllm_sm100/fused_moe_trtllm_sm100.so
```

The FlashInfer entries mirror SGLang's pinned cu130 Dockerfile packages.
Since FlashInfer 0.7, `flashinfer-jit-cache` is a metapackage and the shared
objects live in per-architecture providers; the contract names the B200
(`sm100a`) provider that holds them. `nvtx` satisfies the separate NSYS iteration-range preflight. The
prebuilt cache wheel, rather than a worktree-specific Ninja directory under
`~/.cache`, owns the shared objects. If the declared wheel does not contain a
required module, the profile fails before loading model weights instead of
compiling it during server startup.

The pinned SGLang version currently uses a CUDA 13 user-space stack. On a host
whose driver needs NVIDIA forward compatibility, set `driver_compat_lib_dir`
in `profile.yaml` to an unpacked matching `cuda-compat` library directory. The
launcher validates `libcuda.so.1` there and records the path in launch metadata.
Do not modify the global `LD_LIBRARY_PATH` to make one capture work.

Model weights: the align config uses the HF repo id `meta-llama/Meta-Llama-3-8B`,
resolved from the shared cache at `HF_HOME=/m-coriander/coriander/hf`. Confirm the
launching shell has `HF_HOME` set (the alignment env inherits it) and the repo is
present under `$HF_HOME/hub/models--meta-llama--Meta-Llama-3-8B`.

Verify end to end before a real capture:

```bash
export NSYS_BIN=/absolute/path/to/nsys
"$NSYS_BIN" --version
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader   # pick an idle GPU
```

## NVTX marker contract

`alignment.runner` sets `VLLM_NVTX_SCOPES_FOR_PROFILING=1`. The instrumented
fork then emits one canonical inline, indexed range family:

```text
vllm_iteration(N): preprocess
vllm_iteration(N): forward
vllm_iteration(N): postprocess
vllm_iteration(N): sample
vllm_iteration(N): bookkeep
vllm_iteration(N): eplb
```

Indexed text is part of the profiling contract, not merely a display label.
NSYS may intern it into `StringIds` during SQLite export, so readers resolve
`text`/`textId` while still accepting only indexed labels. Do not add a paired
`gpu_model_runner: <phase>` alias around the same work: it contains no extra
information and historical dual-marker traces double-counted kernels.

The default OpenAI-server capture mode is worker-owned `cuda_profiler_api`, not
an NVTX capture trigger. The outer command uses
`--trace-fork-before-exec=true --capture-range=cudaProfilerApi
--capture-range-end=repeat:<N+1>` for the N windows of one server; the server is launched with
`--profiler-config.profiler=cuda`; and the alignment runner calls
`/start_profile` immediately before replay and `/stop_profile` when the window's
`capture_duration_seconds` are over, or after the replay without one. This is
the vLLM-documented boundary that arms CUPTI inside the spawned CUDA EngineCore. On Nsight Systems 2024.6, an outer NVTX-triggered
capture can retain all child NVTX ranges and graph-creation metadata while
silently recording zero replay kernels. Keep `capture_mode: nvtx` only as an
explicit diagnostic fallback.

The runner never searches `PATH` or machine-specific CUDA/Nsight installation
directories. Set `nsys.executable` in the profile config or export `NSYS_BIN`
with an absolute executable path. That exact resolved path and its reported
version are reused for capture and SQLite export and persisted in launch/result
provenance.

Unpaired markers such as `gpu_model_runner: ModelRunnerOutput` remain because
they describe separate output/bookkeeping work. `execute_context_C(CT)_generation_G(GT)`
remains a diagnostic annotation. The human `Iteration(N): ...` line is not an
analyzer API: the separate `VibeSimAlignmentIteration {json}` line is the
authoritative request/token shape, stage, and full-run EngineCore observation
source. Schema v2 carries `observed_start_monotonic_ns`,
`observed_end_monotonic_ns`, and `observed_elapsed_ms`. Adjacent starts measure
the complete cadence including the intervening scheduler/bookkeeping gap;
start-to-end preserves the narrower historical result-wait/sampling elapsed
time. These host-clock fields continue after bounded CUPTI capture stops and do
not replace NSYS GPU timestamps for kernel attribution. The record carries exact
`prefill_chunk_pairs` as `[prefix_len, append_len]` and exact
`decode_kv_lens`; the extractor does not parse historical prose formats. The parser
accepts only indexed iteration ranges and attributes kernels by
`kernel.correlationId → runtime.correlationId → indexed phase`. CUDA-graph
profiles must also use `--cuda-graph-trace=node` and verify non-null
`graphNodeId` rows. The launcher defaults Nsight's optional device-side CUDA
Event completion tracing to `--cuda-event-trace=false`: it is not needed for
kernel/NVTX attribution and can trigger cross-stream false dependencies and
Xid 32 faults with multi-GPU NVLink all-to-all backends. The explicit
`nsys.cuda_event_trace` field can override that default for a controlled
diagnostic capture.

Request TTFT/TPOT instrumentation reuses vLLM's native EngineCore events and clock:
`QUEUED` is recorded when `Scheduler.add_request` appends the request to its
waiting queue, and the end is the `EngineCoreOutputs.timestamp` created after
the iteration producing the first token has returned and its model output has
been processed. `engine_core_ttft_ms` spans those boundaries and is decomposed
into `engine_queue_wait_ms` and
`engine_first_schedule_to_first_token_ms`. For chunked prefill the first-token
boundary remains the iteration that actually emits the first token, not the
first prompt chunk.

The same schema-v2 record is emitted once, when the request completes. Its
`engine_core_decode_ms` spans the first-token EngineCore output timestamp to the
last-token EngineCore output timestamp, and `engine_core_tpot_ms` is that span
divided by `num_output_tokens - 1`. A one-token request records a null TPOT
because it has no inter-token interval. The v1 TTFT-only record remains readable
for older captures.
The extractor removes vLLM completions' `cmpl-<X-Request-Id>-0` envelope into
the canonical req-frontend `request_id` and retains the raw `engine_request_id` for
audit.
The NSYS profile runner extracts these lines to
`profile/vllm/<name>_request_timings.jsonl` and records that path in
`profile_result.json`. The full scheduler metrics JSONL is likewise retained in
`profile_result.metrics_jsonl`; e2e workload analysis consumes it directly and
uses the NSYS iteration IDs only to identify the measured replay's contiguous
segment. These engine-core metrics exclude HTTP/frontend ingress,
tokenization, detokenization, SSE return, `[DONE]`, and client post-processing;
req-frontend's fields remain the client-observed latency measurements.

When API timing instrumentation is enabled, the same request artifact also
contains API-process durations from endpoint entry through the first token SSE
yield. API timing schema v3 decomposes lazy generator activation,
`AsyncLLM.add_request`, waiting for the first EngineCore output, output
processing/fan-out to the per-request collector, collector wakeup, generator
resume, and first-token serialization. The collector interval closes as API
EngineCore-output wait plus output fan-out. The extractor compares durations
within their originating clock domains and never subtracts EngineCore and API
absolute timestamps across processes.

The separate `token_corpus` and `expert_popularity` passes disable the selected
engine's timing instrumentation, so they neither emit nor require this
request-timing artifact. Their model-side ground truth is the expert-load record
stream described above — one rank-synchronized record per forward, which is what
a sampled corpus fold is scored against — plus, for `token_corpus`, the returned
per-token routes; timing evidence always comes from the NSYS pass.
The resulting summary follows
[`alignment/schema/expert_popularity_v3.schema.json`](../schema/expert_popularity_v3.schema.json):
`counts_by_layer[layer][logical_expert]` is authoritative, while EP degree,
top-k, aggregation scope, and the simulator's rank-major logical partition are
explicit provenance rather than implicit loader assumptions.
The raw expert-load JSONL preserves every canonical EPLB record. When an engine
repeats scheduler evidence on every TP rank, only TP0's copy in each DP group
is canonical; repeated owner records are rejected. The aggregate uses the
configured maximum scheduler/CUDA-graph token count and the YAML-provided
expert count-reduction group size as a conservation ceiling, and excludes
oversized records that flush work accumulated before the replay.
`aggregation` records the ceiling, raw and accepted counts, and every discarded
EPLB step.

For long multi-GPU workloads, set `nsys.capture_duration_seconds` with
`capture_mode: cuda_profiler_api`. The launcher stops CUPTI at that deadline and
then ends the replay: the bounded window supplies representative kernel segments,
and the `workload_metrics` pass, which has no profiler pauses, supplies every
request's TTFT/TPOT. This also avoids letting graph-node tracing perturb
multi-rank collectives for the entire benchmark.

A server started under nsys is not measurably slower while no window is open, so
workload passes share servers with nsys passes. Qwen3.8-27B-NVFP4 on one B200, one
trace at 96 concurrent requests, output tokens/s averaged per server start: 4795
and 4791 bare, 4758 and 4820 under nsys before its first window; TTFT p90 880 and
858 ms against 896 and 862 ms. Replays after a window read like those before it.
GLM-5.3-Flash on four B200s, two bare servers and two under nsys, two cases:
decode steps on one nsys server take as long as on the bare ones (within 0.6%), on
the other up to 1.1% longer; that one started on a heavily loaded host, so the
runs do not tell nsys from the load. Where 1% matters, give the workload passes a
server of their own by capturing each phase with its own command.

After a window closes, nsys spends seconds to minutes converting its raw
`.qdstrm` into the report, and the server waits. The prefix therefore announces
one window more than the server gets, the runner takes each raw file away as soon
as nsys has closed it, and the finish step converts it with the `QdstrmImporter`
beside the same `nsys`. The rows are identical to a report nsys wrote itself.
The importer records its input path and the host name in the report, so on a host
it runs in its own user, mount and host-name namespaces (`unshare`), where they
read `/mnt/<case>.qdstrm` and `capture`. Where unprivileged user namespaces are
forbidden (Ubuntu 24.04 by default), it converts without them: that report works
locally but is recorded as private.

nsys also copies the environment of **every process it can read under `/proc`**
into the report, not only the server's. On a host that is every shell, editor and
agent of yours, with the API keys they export. So:

- where nsys would see the host's processes (`--runtime host`, or a container that
  shares them, such as enroot's), it runs in a process namespace of its own, and
  the capture fails where that is forbidden; an image capture, the default, is in
  its container's and needs nothing from the host;
- the server is started with only the variables that an engine, its libraries or
  its compilers read, and never a credential such as `HF_TOKEN`
  (`alignment/profiler/engine_env.py`). Put any other variable a capture needs in
  the config's `python_runtime.environment`. That and `server.extra_args` refuse a
  credential, because both are saved with the capture.

Beside each report, `<case>.privacy.json` lists what speaks against publishing it:
captured or converted under a host's own name or path, or in a container where a
process holds a credential (a RunPod pod's `RUNPOD_API_KEY`). Each node writes its
own, and the finish step adds the finished report's sha256. Until then (between
`--capture-only` and the first `--resume`) never copy a pass directory over an older
one: the finish step would vouch for whatever report it finds. Such a private report
is fine for local use; its directory is made readable only by you, and `alignment-campaign
bundle` refuses it, as it does a report that no such file describes.
Never run a bare `nsys profile` on a host for a report you mean to share.

NSYS exports the CUPTI runtime and kernel tables without lookup indexes. Before
attribution, the parser adds persistent `vibesim_` indexes on
`runtime(globalTid, start)` and `kernel(globalPid, correlationId, start)` to the
exported SQLite derivative. The `.nsys-rep` remains the immutable capture. The
indexes do not change event rows or attribution results; they prevent one full
runtime/kernel table scan per indexed phase range and are reused by later parse
runs.

## Parser output contract

`python -m alignment parse` writes two views of the same capture. The
`iteration_details` list is the ground-truth timeline; `kernel_names` maps its
integer `name_id` values to complete demangled kernel names. (`json` represents
those integer dictionary keys as strings.) `by_stage` and `all` are derived
summaries for later comparison and statistics. Do not treat a summary category
as a replacement for the underlying kernel launches.

`kernel_sequences` is the folded human-labeling inventory derived from that
timeline. For each captured phase it exact-deduplicates the complete ordered
kernel sequence, then replaces only exact contiguous repetition with a
`repeat.count + body.kernels` node. Stored kernel occurrences carry their full
demangled `name` and parser-owned `suggested_category`; there is no numeric
kernel catalog. Each unique sequence owns its source `iterations`, so no
materialized iteration-assignment index is stored. Expanding the program and
deriving `sequence_id:ordinal` must reproduce the original sequence exactly.
The profile runner writes this schema-v2 catalog separately as
`profile/kernel_sequences.json` for copying and labeling.

Each `iteration_details` entry contains the indexed iteration, its
`iteration_type` (`prefill` or `decode`), the raw vLLM metrics row, and one or
more selected NVTX ranges. Each range contains every owned kernel in
chronological launch order:

```text
iteration_details[]
  iteration, iteration_type, stage, metrics
  ranges[]
    device_id, worker, phase, start_ns, end_ns
    kernels[]
      ordinal, name_id, category, start_ns, end_ns
      stream_id

kernel_sequences.<phase>
  unique_sequences[]
    sequence_id, iterations, expanded_kernel_count
    program[]
      kernels[] {name, suggested_category}
      or repeat {count, body.kernels[]}
```

Complete demangled names occur once in `kernel_names`; timeline records carry
only `name_id`. `ordinal` is one-based within its range. All timestamps are the
raw NSYS nanosecond timeline. Relative offsets and durations are intentionally
not serialized because they are derived directly from the range and kernel
start/end timestamps. Runtime correlation, launch-shape, and resource fields
are used only while parsing and are not repeated in every kernel record. The
parser's `--range-mode` controls whether those ranges cover only `forward`, all
indexed `phases`, or an `envelope`; `phases` is the default so the ground-truth
timeline does not silently omit preprocessing, sampling, or bookkeeping.
`by_phase` keeps the derived summaries separated by phase, and the later
timing-predict config explicitly selects `input_builder.measured_phase`. The
range mode does not change the per-kernel record schema.

## Launch contract

Do not launch this profiler directly or keep run configs in this implementation
directory. Create one dated experiment directory and preserve every phase config
there; each may be YAML or JSON. The profile is the first capture-producing stage;
the simulation runs later (after kernel-align derives the multiplier it injects):

```bash
uv run python -m launcher alignment profile logs/<experiment>/profile.yaml
# ... timing-predict, kernel-align ...
uv run python -m launcher alignment sim logs/<experiment>/simulation.yaml \
  --gpu-time-multiplier-from logs/<experiment>/analysis_kernel
```

`profile.yaml` is only the vLLM/req-frontend/NSYS run input. It owns one artifact
root and contains no timing-predict or analyzer policy:

```yaml
schema_version: 1
name: llama3_8b
log_dir: ./profile
gpu: NVIDIA H200
server: ...
nsys: ...
workload: ...
```

The launcher removes an inherited `VLLM_API_KEY` from the local vLLM server
subprocess. The paired req-frontend replay client intentionally targets an
unauthenticated loopback endpoint; ambient shell credentials must not turn that
private measurement boundary into an authenticated API and fail preflight with
HTTP 401.

The same launch boundary enables vLLM prompt-token details by default. req-frontend
performs a mandatory two-request prefix-cache preflight and reads
`usage.prompt_tokens_details.cached_tokens`; experiment presets do not need to
repeat `--enable-prompt-tokens-details` in `server.extra_args`.

vLLM launches through `python -m vllm.entrypoints.cli.main serve` with
`server.api_server_count` HTTP API processes, 4 when unset. The deprecated
`vllm.entrypoints.openai.api_server` module parses `--api-server-count` but
always runs one process. One process admits a burst of concurrent requests into
EngineCore serially: on GLM-5.3-Flash TP4, 256 simultaneous requests entered
EngineCore up to ~240 ms after the client sent them, so EngineCore TTFT started
its clock late and client TTFT inflated. After readiness the launcher requires
the log line `Started N API server processes` and fails otherwise; the flag
belongs in `server.api_server_count`, never `server.extra_args`. `/load` is per
process, so the idle wait needs 4 consecutive zero reads per process. SGLang
has no equivalent and rejects the field.

The simulation preset independently uses `io.log_dir`. Paths in `profile.yaml`
are resolved relative to that file.

The profiling config's `workload.frontend.path` should equal the simulation
config's sole `workload.trace_files` entry. `workload.frontend.type` selects a
typed req-frontend trace format: `independent` for
`id,input_len,output_len,arrival_time`, or `session` for the canonical
round/prefix/tool-wait schema. Request construction is
currently synthetic text and reads `workload.text_file` plus
`workload.tokenizer` directly. Add a tagged request-builder config only when
another implementation has real runtime dispatch. No missing fields are filled
with zeros.

After inspecting `profile/parsed.json`, write the typed `vllm_text/single`
conversion in `timing_predict.yaml`. After timing-predict exposes simulator
slots, copy `profile/kernel_sequences.json`, add an explicit embedded label to
every stored kernel occurrence, and reference that labeled JSON from
`analyze.yaml`. Capture and timing-predict never consume those labels. See
`../README.md`; the labeled copy belongs beside the experiment configs.
