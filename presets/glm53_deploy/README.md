# GLM-5.3 (non-Flash) NVFP4 deployment study on B200

Presets for the GLM-5.3 non-Flash serving study: PD disaggregation, pure decode, prefill alone and colocated serving, on
AgentX. All simulation, B200 kernel rows from `profiling/profile_db/`. Every preset passes `--export-missing` with 0 missing
specs on this branch.

```bash
bash trace/pd_cluster/make_all.sh          # or fetch traces/agentx_pd from HF (below) and zstd -d into trace/pd_cluster/
uv run python -m launcher presets/glm53_deploy/pd_agentx.yaml --parallelism 11
python presets/glm53_deploy/summarize.py logs/glm53_deploy/pd/full_p24d32_c1024_cap16:56
```

## Workload

One trace per corpus for every load level (load = `max_concurrency`, one slot = one session tree with its subagents), the
pd-cluster study traces in their cross-stream-prefix form:

| trace | corpus | mean prompt / output tokens per request |
|---|---|---|
| `agentx_full_turn0_150k_xprefix.csv` | `semianalysisai/cc-traces-weka-062126` (uncapped; InferenceX's corpus for GLM-5.3) | 218,943 / 1,078 |
| `agentx_turn0_150k_xprefix.csv` | `semianalysisai/cc-traces-weka-062126-256k` | 100,936 / 860 |

`hf://datasets/UW-SyFI/servingstudio-workload@74ba9996ded99434503bc3ec8cf98491dee19dbe/traces/agentx_pd/` (manifests in
`trace/pd_cluster/`). Cross-stream prefix: a subagent's head declares the prompt it shares with its parent stream, so the
prefill side can hit it in the prefix cache. It matters: PD 24P+32D c1024 on the uncapped corpus is 0.765 req/s/GPU with
TTFT p90 2.6 s with it, 0.729 and TTFT p90 6.8 s without (the plain `agentx_full_turn0_150k.csv`). Tool waits are capped at
300 s per wait (AIPerf's AgentX `trace_idle_gap_cap_seconds`, applied per wait). Decode presets use 300k requests sampled
from the plain study traces and folded to pure decode (`trace/pd_cluster/fold_decode.py`).

## Model and kernels

- P (prefill): `glm52_vllm_nvfp4_pp_dsa_moe`, one 8-GPU node as PP8, EP1 trtllm fused NVFP4 MoE (routing: popularity from
  `expert_popularity_glm52_nvfp4_sglang_tp4.json`), DRAM 150 GB + SSD 8 TB per GPU, staged tier loading (area 0.1).
- D (decode): `glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2`, DP-attention + EP8 DeepGEMM NVFP4 mega MoE (routing: the
  GLM-5.3 vLLM DFlash2 k7 route corpus), DFlash2 k7, KV budget 83.881 GB/GPU.
- DSA decode top-k: `best_of_deep_select_measured` (DeepSelect / vLLM persistent top-k priced from rows measured on
  realistic logits; the uniform-template rows are pathological at some context lengths).
- HiSparse (D side): latent in host DRAM (150 GB/GPU), 64k GPU buffer filled with the most recent tokens on arrival, misses
  from replayed real GLM-5.3 top-k (`model/hisparse/glm53_swe_rebench_lru_warm.json`, measured up to ~254k context and held
  flat beyond: optimistic for longer contexts), copy cost from the measured B200 kernel
  (`model/hisparse/glm53_hisparse_widetile512_B200_costmodel.json`).

## Presets and results (window 60-180 min of a 3.5 h run; decode: last two thirds of 1 h)

### `pd_agentx.yaml`: PD

| variant | req/s/GPU | out tok/s/GPU | P90 tok/s/user | TTFT p90 |
|---|---|---|---|---|
| **full_p24d32_c1024_cap16** | **0.765** | 800.5 | 107.2 | 2.55 s |
| full_p16d24_c640_cap16 | 0.673 | 707.6 | 109.9 | 1.17 s |
| full_p16d32_c768_cap16 | 0.674 | 705.6 | 111.9 | 2.64 s |
| full_p24d48_c1280_cap16 | 0.718 | 750.6 | 111.0 | 5.13 s |
| full_p8d16_c384_cap16 | 0.662 | 700.2 | 111.8 | 3.01 s |
| full_p8d8_c256_cap16 | 0.653 | 697.2 | 107.4 | 3.91 s |
| full_p16d24_c480_cap0 | 0.519 | 542.4 | 114.8 | 0.79 s |
| full_p16d32_c1024_cap16 | 0.781 | 807.8 | 110.1 | 15.4 s (P saturated) |
| 256k_p24d32_c1024_cap16 | 1.078 | 931.7 | 111.9 | 1.97 s |
| 256k_p8d8_c256_cap16 | 0.958 | 826.2 | 111.0 | 3.47 s |
| 256k_p16d24_c480_cap0 | 0.736 | 636.4 | 120.3 | 0.72 s |

`capN` = at most N decoding requests per D rank (`pd_decode_rank_cap`). On the uncapped corpus the D side is host-DRAM
bound (about 10 requests per GPU at 150 GB/GPU; see decode), so adding D GPUs beyond 3:4 does not help. Reports before
2026-12-06 used per-concurrency traces with mid-trajectory start lanes: 0.751 / TTFT p90 1.7 s (full) and 1.070 (256k).

### `decode_*.yaml`: pure decode, one node (per GPU output tok/s at the knee / at saturation)

| preset | full: requests/GPU, tok/s, P90 | 256k: requests/GPU, tok/s, P90 |
|---|---|---|
| `decode_hbm_inf` (no HiSparse, HBM unlimited) | 15.9: 1,728 @ 98; 127: 3,486 @ 25 | 15.9: 1,944 @ 110; 127: 4,306 @ 31 |
| `decode_hisparse` | caps at 10.7: 1,244 @ 105 | caps at 24.5: 2,406 @ 88 |
| `decode_hisparse_freecopy` (copy free) | caps at 10.7: 1,265 @ 106 | caps at 24.5: 2,450 @ 90 |
| `decode_no_hisparse` (83.9 GB KV) | caps at 3.9: 530 @ 123 | caps at 11.0: 1,418 @ 116 |

HiSparse costs 1-2% against unlimited HBM at the same batch; its limit is capacity (host DRAM on the uncapped corpus, the
64k GPU buffer per request on the 256k one).

### `prefill_pp8_agentx.yaml` / `prefill_dp8_agentx.yaml`: prefill alone (req/s/GPU, TTFT mean)

| lanes | PP8 full | DP8 tok full | DP8 sh8k_lsh_cp7 full | PP8 256k | DP8 tok 256k | DP8 sh8k_lsh_cp7 256k |
|---|---|---|---|---|---|---|
| 128 | 0.853, 0.36 s | 0.836, 1.61 s | 0.847, 0.81 s | 1.222, 0.50 s | 1.192, 1.35 s | 1.223, 0.58 s |
| 192 | 1.318, 0.71 s | 1.271, 2.67 s | 1.285, 1.63 s | 1.879, 0.93 s | 1.831, 1.91 s | 1.860, 1.13 s |
| 256 | 1.746, 0.92 s | 1.592, 4.15 s | 1.626, 3.19 s | 2.413, 2.06 s | 2.274, 3.88 s | 2.353, 3.01 s |
| 384 | 2.392, 4.72 s | 1.840, 14.0 s | 1.993, 10.8 s | 2.844, 10.7 s | 2.283, 18.2 s | 2.557, 13.5 s |

DP8 matches PP8 throughput at low load but its TTFT is 2-4x higher: one rank prefills a request alone while the EP MoE keeps
the other seven in lockstep. Sequence-sharded indexer + shared budget + low-load CP (`sh8k_lsh_cp7`) closes part of it.

### `colo_agentx.yaml`: colocated DP8 + HiSparse (max_batch_tokens 128)

| conc | full: req/s/GPU, P90, TTFT p90 | 256k: req/s/GPU, P90, TTFT p90 |
|---|---|---|
| 32 | 0.128, 106.8, 4.6 s | 0.214, 105.3, 12.0 s |
| 48 | 0.229, 96.8, 9.2 s | 0.318, 100.2, 15.0 s |
| 64 | 0.310, 89.9, 21.2 s | 0.386, 96.4, 34.6 s |

At P90 about 100 tok/s colocated serving gives 0.2-0.3 req/s/GPU, 3-4x below PD (0.765 full, 1.078 256k) at higher
interactivity and far lower TTFT.

## Not modelled / caveats

- HiSparse miss table flat beyond ~254k context (uncapped corpus has contexts to 990k).
- The sharded indexer and the CP gate are what-ifs (not in vLLM).
- Kernel rows: B200; 273 small-kernel rows measured both here and on pd-cluster keep pd-cluster's values.
