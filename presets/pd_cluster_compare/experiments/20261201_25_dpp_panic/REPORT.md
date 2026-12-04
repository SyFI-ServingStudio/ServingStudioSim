# DP-P AgentX mbt8192_c512 panic — root cause and fix (2026-12-02)

Branch `dpp-panic` (worktree `/raid/kanzhu/ServingStudio/wt-dpp-panic`, off pd-cluster 2551f83d), commit
1e126bef. Not merged.

## Result
- `dpp/agentx/mbt8192_c512` (3 h, AgentX c512, 64/GPU) now completes: t=10,800,000 ms, 248,185 completed.
- Four other runs (60 min each) are bit-identical with and without the fix: `request_slo.parquet` is byte-identical, and
  `summary.json` is identical except `wall_s`/`realtime_x`.
- `just test-cpu` passes: pytest 5937 passed, 35 skipped; Rust lib 2120 passed (includes the new regression test).

Row (`rows.py agentx 1 60 180 'pd44_dpp{mbt}'`, run dir `wt-dpp-panic/logs/20261201_25_dpp_panic/runs/fixed/mbt8192_c512`):

```json
{"opt": "pd44_dpp8192", "trace": "agentx", "mega": true, "conc": 512, "conc_per_gpu": 64.0, "gpus": 8, "out_tok": 2656, "prefill_tok": 17903, "inflight": 0.74, "ttft": {"avg": 10202.24, "p50": 892.1, "p90": 39084.3, "p99": 90218.35}, "tpot": {"avg": 6.16, "p50": 6.06, "p90": 7.24, "p99": 9.04}, "e2e": {"avg": 15452.75, "p50": 5368.6, "p90": 51380.18, "p99": 101761.85}, "tot": 20559, "prefill_per_req": 5892, "extra_recompute": 0.085, "req_s": 24.32, "req_tokens": {"fresh": 5430, "prefix": 96094, "output": 873}, "src": "20261201_25_dpp_panic/runs/fixed/mbt8192_c512 · MegaMoE · 合计 20,559 tok/s/GPU"}
```

## Reproduction
- `repro.yaml` uses the 17_rerun preset with c512, mbt8192 and duration 3,730 s. On cayenne it panics at the same place as
  the pakuchi runs: `glm53_dsa_attn_local.rs:1178`, sim t≈3,720 s, with 76,019 requests completed.
- Backtrace: `PdFlow` → prefill-pool `SimpleDpPoolController` → `IterBatchWorker::start_iteration` →
  `Glm53FlashDflash2Model::eval_into` (target verify) → `Glm53FlashDpAttnEpModel::eval_into` →
  `LayerGroup::eval` → DSA worklet `derive_work`.
- Instrumenting `SpeculativeIterExecution::build_input` showed the only offending entry before the panic: on the prefill
  pool, DP rank 3, request 138115 (session 20666). It is a fresh prompt (13,696 prompt tokens, no declared prefix, no
  resident prefix, 0 output), with `processed_prefill_tokens: 2` and `active_chunk_tokens: 1`.

## Root cause
The scheduler is not at fault. The 8192-token rank budget was nearly spent by the other requests, so this prompt's
first chunk got 2 tokens and its second chunk got 1.

The DP-attention arch's `attention_inputs` (`glm53_flash_vllm_fp8_kda_dsa_moe.rs`) applies vLLM's short-extend rule
(`runs_as_decode`: append == 1 && prefix > 0), so the chunk `(2, 1)` joins the decodes with context `prefix + 1 = 3`.
Under DFlash2 the DSA worklet bills every decode as one uniform `decode_next_n = k + 1 = 8`-row verify group. That puts
8 query rows over 3 keys, and the worklet's input check rejects it.

The GLM-5.2 NVFP4 arch already handles this case. Its `VerifyDecodeSplit::ByQueryLength` path, written for the GLM-5.3
NVFP4 DFlash2 fork, which splits by query length, clamps the appended context to `cache.max(verify_width)`. The
GLM-5.3-Flash path never got that clamp. The bug only shows when a short append's context is below 8, which means
`prefix` ≤ 6 with a 1-token chunk. That needs a nearly full budget at the exact start of a fresh prompt, which is why
only one of 594 runs hit it.

## Fix
- `attention_inputs(pairs, decode_kv_lens, verify_width)` now pushes `max(prefix + 1, verify_width)` for appends that
  join the decodes.
- The DP arch passes its `verify_width` through all its callers: the per-rank normalize, `context_parallel_dsa`, and
  `dsa_with_segments` / `dsa_rank_time_ms` (the DSA-CP probe).
- The TP / PP caller (`normalize_input` in kda_dsa_moe), which has no verify, passes 1.
- The fix changes nothing when `verify_width = 1`, or when an append's context is already ≥ `verify_width`. Every run
  that completed before is therefore unchanged by construction, and the bit-identity checks below confirm it.

Regression test: `glm53_flash_vllm_fp8_dp_attn_ep_moe::tests::a_short_append_under_a_verify_is_billed_at_least_the_verify_width`.
It covers the `(2, 1)` chunk next to an 8-row verify, a long-context append that stays unchanged, the probe path, and
the `verify_width = 1` identity.

## Bit-identity checks (60 min each)
In each run, `request_slo.parquet` is byte-identical between base and fixed, and `summary.json` is identical apart from
`wall_s` and `realtime_x`.
- `dpp_agentx_mbt16384_c512` (75,212 rows)
- `dpp_v31_mbt8192_c512` (133,046 rows)
- `colo_dp4x2_agentx_c512_mbt8192` (60,415 rows)
- `colo_dsacp_agentx_c512` (58,250 rows; exercises the DSA-CP `dsa_with_segments` path)

Locations:
- Base runs: pd-cluster HEAD c05df67b, which differs from 2551f83d only in the artifact HTML. Outputs are in this
  directory under `runs/base/`.
- Fixed runs: `wt-dpp-panic/logs/20261201_25_dpp_panic/runs/fixed/`. The presets are the `check_*.yaml` files in both
  directories.

## Not verified / notes
- I did not count how many short appends with context < 8 the full 3 h run clamped. Before the panic there was exactly
  one, so the effect on this run's numbers is expected to be negligible.
- A pre-existing, unrelated inconsistency remains. The DP arch's rank `rows` counts a short append as 1 row, while the
  DSA worklet bills it a full 8-row group. This is unchanged by the fix, and it also applies to appends with context
  ≥ 8.
- `cargo fmt --check` reports existing diffs in `arch/build.rs` and `arch/config.rs`. They are not from this change and I
  left them alone.
