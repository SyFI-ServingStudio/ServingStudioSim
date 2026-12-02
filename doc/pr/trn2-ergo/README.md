# Amazon Ergo (FP8 experts) on Trainium2 (trn2.48xlarge)

ServingStudio Sim model of `Amazon-FMR/Ergo` (1.1T total / 55B active; FP8 E4M3 routed experts with per-channel
scales, BF16 rest, BF16 KV, no MTP) served by the planned ergo-trn2 engine on one trn2.48xlarge (64 LNC2 cores).
Used for the AgentX layout DSE (ergo-trn2 `docs/DESIGN.md` "Layout decision"). **No Ergo engine exists yet:
nothing here is aligned to an Ergo serving measurement**; the kernel rows are fits of ergo-trn2 device
microbenchmarks, the composition and host constants are carried from the GLM-5.3-Flash R18 fit (which reproduces
GLM's measured 8k1k head within -0.5%).

| Artifact | Role |
|---|---|
| `simulator/src/arch/ergo_neuron_fp8.rs` | the arch `ergo_neuron_fp8` (layout, step, memory, KV layout) |
| `simulator/src/arch/config.rs::ErgoNeuronSpec` | every knob with its default |
| `simulator/src/timing/kernels/gqa_{proj,decode,prefill}.rs`, `profiling/kernels/gqa_*.py` | new Neuron kinds |
| `tools/neuron-bench-import/ergo_rows.py` | profile.db rows (fits of measured kernels + estimates), `--bench` imports measured rows |
| `L1_CONTRACT.md`, `l1_coverage.json` | kinds, args, grids, row sources |
| `model/config/ergo.json` | the checkpoint config |
| worker `chunked_prefill.prefix_host_tier_gb` (`worker/kv/shared/prefix_cache.rs`) | host-DRAM prefix tier: KV leaving (or never fitting) the HBM prefix cache moves to an LRU host tier and is reloaded on a hit; reload time not modeled (counts logged as `[prefix host tier]`) |

## Model

- Layers: 0 = local + dense FFN (32768, relu2); 1..63 MoE; global attention at (l + 1) % 4 == 0 (16 layers, NoPE),
  others sliding window 512.
- Layout knobs: `world` 64, `attn_tp` (8/16/32/64; KV head replicated past 8 unless `kv_split`, which stripes it by
  context), `global_cp` (DP groups a global layer's KV is striped over; the worker then sees `dp / global_cp` pooled
  KV partitions), `moe_dispatch` all_gather (GLM engine style; shared expert + dense TP64) | all_to_all (shared/dense
  TP over the group; costs 2 GB/core at TP8, does not fit), `moe_tp` (expert TP inside EP groups, + fp32 partial
  all-reduce), `prefill_split` (one long chunk cut over the partition's groups), `lm_world` (lm_head over 64),
  `embed_on_host`, `hbm_reserve_gb`, buckets, host model, `kind_time_scale` what-ifs (kinds: `moe_partial`,
  `attn_global`, `attn_local`, `gqa_proj`, `all_gather`, `reduce_scatter`, `all_to_all`, ...).
- Memory: refuses layouts that do not fit (two replicas: 38.4 GB/core of weights); the free HBM per core is the KV
  budget (`[build]` log line); global KV 64 KiB/token one copy, local window 192 KiB/token x 512.
- Decode attention is priced by each request's own KV (paged), not the longest; MoE by the real (unpadded) rows.

## AgentX driver

`~/ergo-sim-runs/agentx/tools/` (from GLM's agentx-uc-01): `conv.py` (uncapped corpus -> session trace, harness
warm-up, subagents, think times), `scenario.py NAME '<spec>'` (warm pass + fixed-point closed loop + metrics),
`mkpreset.py` (spec -> preset), `metrics.py` (harness-like: 900 s window after warm-up, tok/s/chip over 16 chips,
TPOT p50, p90 interactivity = 1000 / p90 TPOT), `split.py` (step-time split by category), `table.py`, `batch.py`.
Token counts are GLM-tokenizer counts from the corpus hashes (Ergo's tokenizer differs).

## Caveats

- The C32 metric is noisy: two trace seeds of the same layout differ by ~15% (1706 vs 1961 tok/s/chip).
- Not modeled: host-tier reload time (DMA, overlappable), first-use compile stalls, sampling, the router kernel
  (estimate), all-to-all (estimate), 64-rank collectives (scaled from 32-rank rows).
- The GLM composition factors (decode 1.105, prefill 1.53) and host constants are GLM's engine, not Ergo's.
