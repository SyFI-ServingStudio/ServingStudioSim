# Amazon Ergo MXFP4 + DSpark on B300 (vLLM and SGLang, TP8 + EP8): modeling and evidence

## 1. Deployments modeled

Checkpoints: `Amazon-FMR/Ergo` (snapshot `5700ec7d`) and the proposer `Amazon-FMR/Ergo-dspark`
(snapshot `dd6ea892`). The model is described in [`../ergo-mxfp4/README.md`](../ergo-mxfp4/README.md).
Hardware: one HGX B300 NVL8 (8x B300 SXM6 AC, SM103), on lor compute nebius uk-south1.

| | vLLM | SGLang |
|---|---|---|
| Image | `vllm/vllm-openai:amazon-fmr-ergo` (private `7fd7b0f`; engine `vllm-ergo`) | `lmsysorg/sglang:ergo` sha256:0fc59d2f (private build; nearest public commit `f27c133c`; engine `sglang-ergo`) |
| Attention | TP8, sequence parallel, FP8 KV on global layers only | TP8 over every token, FP8 Q and KV on every layer (`trtllm_mha`) |
| MoE | `deep_gemm_mega_moe` EP8 | MegaMoE EP8 (`SGLANG_ERGO_MEGAMOE_IMPL=deepgemm`), rank slice `ceil(T/8)`, `broadcast_y` |
| Shared expert | fused in MegaMoE | TP-sharded outside MegaMoE (`--enable-shared-experts-attn-tp`) |
| Spec decode | DSpark k=8, probabilistic, block rejection | DSpark block 8, greedy verify |
| Chunked prefill | 8192, `mix` | 16384, extend or decode per step (`separate-prefill-priority`) |
| Max running | `--max-num-seqs 64` | `--max-running-requests 64` (the same `max_num_seqs` cap) |
| Arch | `ergo_vllm_mxfp4_tp_attn_ep_moe_dspark` (#147) | `ergo_sglang_mxfp4_tp_attn_ep_moe_dspark` (new) |
| Pack | `ergo_mxfp4_b300_tp8_ep8` | `ergo_mxfp4_b300_sglang_tp8_ep8` |

## 2. How the SGLang arch is modeled

`simulator/src/arch/ergo_sglang_mxfp4_tp_attn_ep_moe_dspark.rs` follows the SGLang nsys capture,
kernel by kernel:

```text
prologue      embed (fp32 VocabParallelEmbedding) + fp32 AR, l0 attention norm
per layer     wqkv, q/k norm (+RoPE on SWA), FP8 Q quant + KV store, trtllm-gen FP8 attention,
              wo, AR, norm+residual+norm
layer_0 FFN   dense ReLU^2 up/act/down (TP), AR, norm+residual+norm
MoE FFN       shared up/act/down (TP) + AR; router GEMM, top-k, pre-dispatch, MegaMoE on the
              rank's slice (one launch per 1920 rows/rank); shared norm; norm+res+norm
epilogue      lm_head (fp32), NCCL logits all-gather, logits processing, grammar bitmask, argmax/verify
draft ctx     fc over the 5 captured layers, hidden norm, per-layer K/V proj + norm/RoPE/store
draft block   mask embedding + AR, 5 x (qkv, q/k norm+RoPE, KV store, BF16 SWA attention, o, AR,
              norm, gate_up, SiLU-and-mul, down, AR, norm), lm_head, logits all-gather, 8 Markov steps
```

- **All-reduces.** SGLang custom all-reduce v2 below its size cap, NCCL above. Each is
  followed by the copies SGLang makes.
- **Global-layer decode.** Uses `SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS=32`, which every
  capture ran (backend `sglang_trtllm_gen_kv_splits32`).
- **KV pool.** `attn_gpu_memory_gb` is SGLang's logged full pool
  (`max_total_num_tokens` × 4096 B per GPU).
- **SWA pool.** SGLang's separate pool for the 48 sliding-window layers is **not modeled**:
  it is assumed large enough (see Known gaps).
- **Scheduler options** (speculative worker, all opt-in):
  - `prefill_decode_interval` / `_min_bs`: SGLang `--prefill-decode-interval`.
  - `prefix_tiers`: HiCache DRAM tier.
  - `max_num_seqs`.
- **Frontend.** The `dependency` tag replays AgentX trees: children spawn after their
  parent's turn, joins wait for their children. AIPerf's idle caps are workload options:
  `tree_idle_cap_s` shifts a tree's pending waits only while nothing of that tree is in
  flight, and `system_idle_cap_s` only while nothing at all is.

## 3. Kernels

Rows added on B300 are listed in `PR.md` (Dependencies).

- **SGLang backends (new).** All run in the SGLang Ergo image:
  - `single_gemm/sglang_torch_linear`;
  - `elementwise/torch_sglang`;
  - `paged_attn_batch_{decode,prefill}/sglang_trtllm_gen`, and
    `paged_attn_batch_decode/sglang_trtllm_gen_kv_splits32`;
  - `all_reduce` and `row_all_gather/sglang_tp`;
  - `mega_moe_relu2_postnorm/sglang_deepgemm`. It runs only in the new `sglang_ergo_env`,
    because `deep_gemm.mega` exists only in the Ergo image.
- **MegaMoE routing.** The SGLang MegaMoE rows are measured on the routes of the vLLM B300
  capture of the same trace; SGLang's recorder does not support Ergo. Uniform-route rows
  exist too; the public preset uses them.
- **B300 fixes.** CUPTI from CUDA 13 on SM103, the sm_103a MNNVL fix, the SM103
  all-reduce fusion budget, and the `gpu/spec.json` alias.

## 4. Check 1 (kernel)

Tables are in `PR.md`. Source:
`logs/<run>/01_tp8_ep8_diverse_100/analysis_kernel/reports/alignment_iteration_report.json`.
The vLLM run is `logs/20261204_0_ergo_b300_vllm_phase1`, the SGLang run
`logs/20261204_1_ergo_b300_sglang_phase1`.

SGLang per-operation errors, signed, sim vs measured, by share of measured kernel time:

| Operation | Share | Error | Note |
|---|---:|---:|---|
| `moe.mega_moe` | 46.1% | -0.6% | |
| `attn.all_reduce` / `ffn.all_reduce` | 6.9% each | -9.4% / -9.1% | `sglang_tp` rows read low at decode sizes |
| `attn.wqkv` | 3.5% | +11.0% | |
| `attn.qk_norm` | 3.0% | **-75.3%** | SGLang runs an elementwise strided copy before each q and k `fused_rmsnorm`; the slot prices only the norms |
| `attn.decode` / `attn.prefill` | 2.9% / 2.0% | +10.8% / +7.0% | |
| `ffn.down` | 2.2% | +18.1% | |
| `moe.shared_norm` / `moe.chunk_copy` | 1.7% / 1.5% | -16.9% / -52.1% | prefill-row copy and norm under-priced |
| `moe.router` | 1.4% | +13.9% | |
| `moe.pre_dispatch` / `moe.route_topk` / `ffn.relu2` | <1% each | +103% / +42% / +71% | small elementwise kernels over-priced |

- **SGLang label rules.** `presets/alignment/ergo_mxfp4_b300_sglang_tp8_ep8/label_rules/make_rules.py`.
  SGLang runs draft and target under one `forward` range on one stream, so draft and
  target kernels are told apart by their neighbours. Measured by name-weighted counts, the
  rules map 98.9% of forward kernel time; the analyzer's duration coverage is 97.27%.
  Left unmapped: graph metadata, cache-location assignment, the DSpark per-layer tap
  copies, and `process_batch_result`.
- **vLLM largest per-op misses.** `epilogue.batch_sharded_sample` -74% and `_comm` -95%
  (1.7% of time together), `mega_moe.topk` -42%, `attn.qk_norm_rope` -38%,
  `dspark.collectives` -51%, `mega_moe.router` +27%, `sp.all_gather` +21%. MegaMoE, 58% of
  time, is +0.5%.

## 5. Simulation (Check 3) and the schedule (Check 2)

The tables are in `PR.md`.

- **SGLang TPOT mean +101.8%: one request.** Request 33 has a 9,434-token prompt and 3
  output tokens. Its sim TPOT is 1,500 ms against 10.8 ms measured, and it alone adds
  15.2 ms to the 98-request mean. Without it the mean is +4.6%; the p50 and p90 agree
  within 10%. The sim's first token for it lands at 36,312 ms (TTFT 2,501 vs 2,141 ms),
  after request 34 (122,879-token prompt) arrives at 36,240 ms. Prefill priority then runs
  request 34's eight 16K chunks before request 33's single decode round, 3.0 s. In the
  capture, request 33's first token came before request 34 arrived. The cause is a TTFT
  error on one request, not the TPOT model.
- **Check 2, both engines.** Totals agree: prefill tokens are 2.062 M on both sides, and
  request-rounds are 28,935 vs 28,987 (SGLang) and 29,093 vs 29,091 (vLLM). The faster sim
  (+3.0% and +1.4% output tok/s) packs those rounds into fewer iterations, so iterations
  fall and decode batch, prefill tokens per iteration and scheduled KV rise. With a 1%
  tolerance, a 1–3% faster simulation cannot pass; no scheduler bug was found.
- **vLLM TTFT -11.3%.** Inside the 12% tolerance; unchanged from the ergo-align run
  (-11.6%).

## 6. Changes that reach other models

See `PR.md`. Main's `vllm` and `sglang` engines are unchanged; the Ergo engines are separate
variants (`vllm-ergo`, `sglang-ergo`). Everything else is opt-in, B300-only or additive. Two
checks back this:

- vLLM simulator outputs are byte-identical to the vLLM-only commit;
- the campaign tests render and calibrate every pack as before.

## 7. Modeling choices

- **vLLM is its own engine variant too**, `reference_engines/vllm-ergo`. Main's `vllm`
  (`c5db9bd`) serves every other model; the Ergo packs set `reference_engine: vllm-ergo`.
- **SGLang is its own engine variant**, `reference_engines/sglang-ergo`, not a new `sglang`
  base. The nightly `9d547e19` and patches 0001–0008 serve every other SGLang pack and
  fill. A pack selects the variant with `reference_engine: sglang-ergo`; `engine` stays
  `sglang`, so launch and log parsing do not change.
- **The image is a private build.** Its `/sgl-workspace/sglang` checkout is `64f2f82a2c`
  plus uncommitted edits. BASE.yaml names the public Ergo day-0 commit `f27c133c`, whose
  `python/` tree is closer (76 vs 222 of 6,953 shared files differ). Patch 0001 applies to
  both.
- **Acceptance for SGLang.** SGLang's DSpark exposes no spec-decode counters, so the pack
  takes the acceptance chain from the per-round `accepted_draft_tokens` in the workload
  pass (`calibration.counters_from_metrics`), plus the per-output-position buckets.
- **One running-request cap.** `--max-running-requests` reuses `max_num_seqs` rather than a
  second cap.
- **No fitted constants.** There is no frontend or ingress delay and no SWA pool model.

## 8. Known gaps

- **SWA pool not modeled.** SGLang sizes the sliding-window layers' pool with
  `--swa-full-tokens-ratio`. The cookbook's 0.03–0.05 loses idle sessions' windows under
  multi-turn load, which lowers the prefix hit rate and raises TTFT. On AgentX c64 B300 a
  ratio of 0.2 took fresh/ideal prefill from 1.38 to 1.18 and mean TTFT from 7.2 to 4.6 s.
  The simulator predicts the result for a pool large enough; use 0.2.
  `reference_engines/README.md` and the public preset say so.
- **Public SGLang preset uses uniform routing.** The B300 route corpus is not on HF, and
  uniform routing prices a decode step about 15% above the captured routes (bs 4–12,
  100K context, block 6). There is no SGLang public sim preset, because one needs a
  captured corpus on the hub. The B300 packs reference the corpus through a local `logs/`
  path.
- **vLLM drift vs `ergo-align@2d75ac3f`.** The three Ergo vLLM presets move by at most
  1.4% (table in `PR.md`). The SGLang additions are excluded as the cause (byte-identical
  vs 7adb5a02); main's move and the merged DB are the candidates, not bisected.
- **Not covered here:** Phase 2, other deployments (DP, PDI and HiCache settings beyond
  the AgentX studies), and the GPU test tier.
- **Throughput under closed-loop AgentX load is optimistic.** From the AgentX studies on
  the parent branches, not this PR's evidence: closed-loop throughput is 10–14% above
  measured at c8, c16, c46 and InferenceX c64. Under load the sim runs 6–16% more decode
  iterations per second than the server log (c46: 31.8 vs 30.1/s; c64: 22.4 vs 19.3/s). Short-tail AIPerf
  ITL values below 2 ms/token are an open measurement question.

## 9. Reproduce

```bash
# Phase 1, both packs (captures symlinked into logs/ as in the summaries)
for P in ergo_mxfp4_b300_tp8_ep8 ergo_mxfp4_b300_sglang_tp8_ep8; do
  uv run python -m launcher alignment-campaign check  --pack $P
  uv run python -m launcher alignment-campaign render --pack $P --host <b300 host> --out-root logs/<exp> --alignment-phase 1
  # link profile_workload / profile_nsys (/ profile_corpus) from the 2026-12-02 captures, then
  for S in timing_predict; do uv run python -m launcher alignment-campaign run --pack $P --out-root logs/<exp> --alignment-phase 1 --phase $S; done
  uv run python -m launcher alignment-campaign label --pack $P --out-root logs/<exp> --alignment-phase 1
  for S in analysis_kernel simulation analysis_e2e; do uv run python -m launcher alignment-campaign run --pack $P --out-root logs/<exp> --alignment-phase 1 --phase $S; done
  uv run python -m launcher alignment-campaign extract --pack $P --runs logs/<exp> --out logs/<exp>/metrics_phase1.json --alignment-phase 1
  uv run python -m launcher alignment-campaign compare --pack $P --measured logs/<exp>/metrics_phase1.json --alignment-phase 1 --markdown
done
just ref build-image vllm-ergo
just ref build-image sglang-ergo
```
