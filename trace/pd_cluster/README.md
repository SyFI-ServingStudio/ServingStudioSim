# AgentX and TraceLab v3.1 study workloads

The two agentic workloads of the GLM-5.3 colocated-versus-PD studies. The CSVs here are generated, git-ignored, and
pinned by the tracked `*.manifest.json` beside each one (inputs, parameters, sha256 of the output). Regenerate
everything from the repo root, after `source <workspace>/.env` (the script's header lists its inputs):

```bash
AGENTX_PY=<agentx-harness 1.0.7 venv>/bin/python V31=<tracelab-v3.1-pd dir> bash trace/pd_cluster/make_all.sh   # CPU only
```

The two recommended GLM deployments need one trace each, made by name (public inputs only, 5-10 min each, about 15 GB
and 11 GB with the `.requests.csv` sidecar):

| Preset | Trace |
| --- | --- |
| `presets/glm53_pd_b200.yaml` | `agentx_full_turn0_150k_xprefix` |
| `presets/glm53_flash_pd_b200.yaml` | `agentx_turn0_150k` |

```bash
uv venv --python 3.12 <venv> && uv pip install --python <venv>/bin/python agentx-harness==1.0.7
hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 traces.jsonl --revision 23f152f6f0f9399a85901b89a6458def0ef16729
hf download --repo-type dataset semianalysisai/cc-traces-weka-062126-256k traces.jsonl --revision 8fecd2fc56694469f758f0afbbb6335ad3043740
AGENTX_PY=<venv>/bin/python bash trace/pd_cluster/make_all.sh agentx_full_turn0_150k_xprefix agentx_turn0_150k
```

Every file carries an `accept_rate` column (the `speculative` tag), the GLM-5.3 DFlash2 per-position chain of
`presets/glm53_dflash2_smoke.csv`: the speculative worker refuses a request without one.

## AgentX

**Study trace (2026-12-03): `agentx_turn0_150k.csv`**, one file for every load level. 150,000 session trees, all
starting at turn 0 (`--concurrency 0`: no mid-trajectory snapshot lanes); the load is the preset's `max_concurrency`
(one slot = one session tree with its subagents). Published zstd-compressed with its `.requests.csv`, manifest and
the stage-1 graph at `hf://datasets/UW-SyFI/servingstudio-workload@c3b749ffec9597eec299920c698a2a943d0e9bf5/traces/agentx_pd/`
(README + SHA256SUMS there). It replaces the per-concurrency `agentx_long_c{N}` traces (4x recycles, HF commit
a5622cfe), which ran out of trees before 180 min at low load and under-reported throughput (PD at 64/GPU by 12-16%).
Checked with 6 h runs: 60-180 vs 180-360 min within ~2%; this trace vs dedicated 16x-recycle per-load traces within ~1%.

**Uncapped study trace (2026-12-04): `agentx_full_turn0_150k.csv`**, the same construction on the uncapped corpus
`semianalysisai/cc-traces-weka-062126` (393 traces, 98,827 requests; per-request input up to 990,016 tokens), which is
the corpus InferenceX replays for GLM-5.3 (its `infx/bench/agentic/traces.py` caps only dsr1 / qwen3.5 / qwen3.8next).
37,720,188 rows, mean prompt 218,943 / output 1,078 tokens per request (the 256k trace: 100,936 / 860). Published at
`hf://datasets/UW-SyFI/servingstudio-workload@762bc15e970a73d34eff0c3e38ea9a0cdd8d7d54/traces/agentx_pd/` with its
graph `agentx_graph_062126_full.json.gz`. Use it to compare with InferenceX; its 60-180 min steady state has not been
re-checked (the 256k trace's was).

Cross-stream-prefix versions `agentx_turn0_150k_xprefix.csv` and `agentx_full_turn0_150k_xprefix.csv` (same rows and
sidecars, plus `prefix_from/prefix_from_len`; HF commit 74ba9996) are what the GLM-5.3 non-Flash study
uses; `agentx_{,full_}decode_k7.csv` are their pure-decode folds (`fold_decode.py`, 300k sampled
requests). Both plain study traces are generated with `--no-cross-stream-prefix` (no `prefix_from` columns). Without
it the generator declares a stream head's prompt shared with earlier streams (cross-stream prefix,
`prefix_from/prefix_from_len`, `trace/README.md`).

The `agentx` scenario of agentx-harness 1.0.7 (AIPerf) as `pp-impl/lanes/release/benchmarks/agentx.py` ran it:
corpus `semianalysis_cc_traces_weka_062126_256k` (HF `semianalysisai/cc-traces-weka-062126-256k`, 393 traces,
68,266 requests), `--random-seed 20260707`, closed loop with `--concurrency` lanes, `max_completion_tokens:1`.

- Stage 1, `trace/agentx/aiperf_graph.py` (runs in the agentx venv): AIPerf's own `WekaTraceLoader` builds the
  conversation graph (root, subagent and flattened-agent chains, SPAWN branches, joins, end-to-start delays,
  cross-stream replay barriers). Only prompt synthesis is stubbed out. Output: `agentx_graph_062126_256k.json.gz`.
- Stage 2, `trace/agentx/agentx_to_sessions.py`: lanes, start-point snapshots, warm-up primers, recycling, prefix
  lengths and waits, written as session-execution-v2 rows with the `dependency` tag. Its docstring lists how each
  AIPerf replay rule maps, and which are approximated.
- `prefill-only`: every request asks for 1 output token, as the release runs did. `full`: recorded output lengths.
- `--concurrency N` with `--warmup-per-lane` builds the release runs' shape instead (N snapshot lanes with warm-up
  primers; the release runs used 10 primers per lane at c128 and 1 at c256/c512). The study traces use
  `--concurrency 0 --warmup-per-lane 0`.
- Presets: `input_file_tags: [dependency, speculative]`, `arrival_mode: saturated`, `max_concurrency` = the lane
  count of the file. One slot is one session tree: it frees when the tree and all its subagents finish.
- Warm-up requests (primers and the accelerated substage) ask for 1 output token in both modes, as AIPerf's do.

Measurement window: `<file>.requests.csv` gives every request id its lane, tree, source identity and `phase`
(`warmup` = AIPerf's warm-up primers and accelerated warm-up; `profiling` = the rest). The window is the 900 s
(release `--benchmark-duration`) after the last warm-up request completes; a profiling request counts when its first
token falls inside it:

```bash
uv run python trace/agentx/window.py <run log_dir> <trace>.csv
```

The study traces have no warm-up phase; the window matters only for release-shaped traces.

## TraceLab v3.1 (`v31pd_preserving_spec.csv`, `v31pd_d150_prefill_spec.csv`)

The two files of `data/tracelab-v3.1-pd/` (README there), 8,723 sessions, 994,110 rounds, Poisson 1 session/s:

- `v31pd_preserving.csv` -> `v31pd_preserving_spec.csv`, full serving: waits hold no decode time; the simulator
  runs decode. Only the `accept_rate` column is added.
- `v31pd_d150.csv` -> `v31pd_d150_prefill_spec.csv`, prefill-only: waits already hold (output_len-1)/150 s of decode.
  `trace/pd_cluster/v31_for_sim.py --prefill-only` sets output to 1 token and caps each prefix at what the server
  holds (previous prompt + 1 output token), the no-KV-hand-back rule of `data/tracelab-v3.1-pd/m6/make_trace.py`.
  Prompt lengths do not change.

Run shape (Agent Prefill Scheduling v3.1 study): `trace_timed`, `request_rate: 2.0` (the Sim divides each arrival
time by the rate, so the 1 session/s files arrive at 2 sessions/s, as the study's 2 sessions/s), `max_concurrency` swept, `run_to_end: false`,
`duration_ms: 12600000` (210 min). Report the whole window [0, 210) min and the steady window (first token in
[150, 210) min).

`max_concurrency` is the load knob. At 2 sessions/s all 8,723 sessions arrive within 73 min and each then holds
its slot through hours of tool waits, so a cap of 8,723 or more is no cap at all. The 4-GPU study's c3000-c8000
do not carry over: on colocated DP8 every cap from 500 up is deep overload (steady TTFT p50 of minutes). The knee
sits where the active sessions' prefixes stop fitting the KV cache and the prefix hit rate collapses (full: c200
hit 0.96, c300 0.06; prefill-only: c400 0.95, c450 0.16). The preset sweeps bracket that knee and extend above it
for deployments with more KV.

### Clipped and repeated (`v31pd_wait60_spec.csv`, `v31pd_wait60_r10_spec.csv`)

For saturated closed-loop runs (`arrival_mode: saturated`, `max_concurrency` = live sessions):

- `v31pd_wait60_spec.csv`: `v31pd_preserving.csv` with every tool wait clipped at 60 s (`--max-tool-wait-ms 60000`),
  so slots do not park in the multi-hour tail of waits.
- `v31pd_wait60_r10_spec.csv`: the same, x10 (`--repeat 10 --seed 0`): 87,230 sessions, copy k of session s is
  session k*8723+s, all copies shuffled together with each session's rows contiguous. A saturated run admits session
  heads in row order, and the source order is not stationary (sessions 0-4999 average 810-924 output tokens/round,
  5000+ 353-436), so the shuffle keeps the mix flat over the run (each tenth of the file: 577-618 tokens/round). An
  8-GPU c2048 PD run starts <= ~14k sessions in 3.5 h, so 32 GPUs at the same per-GPU load start <= ~56k.
