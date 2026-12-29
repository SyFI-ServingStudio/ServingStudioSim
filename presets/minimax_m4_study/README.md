# MiniMax-M4 study presets

Every B300 deployment the MiniMax-M4 report shows, the rejected ones included: 262 presets, 3260 runs. One file is
one deployment on one trace; its `sweep.concurrency` lists the report's load points. `{trace}` is `agentx` (AgentX) or
`v31` / `v31w300` (TraceLab v3.1). Each file's first line names the runs it was converted from (simulator branch
`minimax-m4`, 5170fbeb).

```bash
uv run python -m launcher presets/minimax_m4_study/<group>/*.yaml --cache-report
uv run python -m launcher presets/minimax_m4_study/<group>/<file>.yaml --no-analyze --parallelism 12
```

Give one launcher call the files of one group: names repeat across groups. The traces are not in git; `trace/m4/README.md`
and `trace/m4/make_all.sh` build them.

## `prefill/`

Prefill tab: ideal, PP, DP, TP, owner and context-parallel (CP-TP) layouts on 8 GPUs, 600 GB DRAM + 2 TB SSD per GPU. Source runs: `/home/kanzhu/m4_runs/20261209_norm/b300/prefill/runs/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| CP-TP, projection group 1 | `{agentx,v31w300}_cp1.yaml` | KV 22.5 GB/GPU, mbt 8192 | 32, C 4 to 3072 |
| CP-TP, projection group 2 | `{agentx,v31w300}_cp2.yaml` | KV 40.6 GB/GPU, mbt 8192 | 32, C 4 to 3072 |
| CP-TP, projection group 4 | `{agentx,v31w300}_cp4.yaml` | KV 49.7 GB/GPU, mbt 8192 | 32, C 4 to 3072 |
| CP-TP, projection group 8 | `{agentx,v31w300}_cp8.yaml` | KV 54.3 GB/GPU, mbt 8192 | 32, C 4 to 3072 |
| DP8 attention, EP8 | `{agentx,v31w300}_dp8.yaml` | KV 22.5 GB/GPU, k=0, mbt 8192 | 35, C 4 to 4096 |
| owner attention g4 | `{agentx,v31w300}_owner_g4.yaml` | KV 49.7 GB/GPU, k=0, mbt 8192 | 33, C 4 to 4096 |
| owner attention g8 | `{agentx,v31w300}_owner_g8.yaml` | KV 54.3 GB/GPU, k=0, mbt 8192 | 33, C 4 to 4096 |
| PP1 x DP8 | `{agentx,v31w300}_pp1dp8_late_even_fl1024.yaml` | KV 22.5 GB/GPU, mbt 8192, late-binding + even split, floor 1024 | 32, C 4 to 3072 |
| PP2 x DP4 | `{agentx,v31w300}_pp2dp4.yaml` | KV 33.8 GB/GPU, mbt 8192, vllm-least-loaded, floor 512 | 32, C 4 to 3072 |
| PP2 x DP4 | `{agentx,v31w300}_pp2dp4_late_even_fl2048.yaml` | KV 33.8 GB/GPU, mbt 8192, late-binding + even split, floor 2048 | 34, C 4 to 3072 |
| PP4 x DP2 | `{agentx,v31w300}_pp4dp2.yaml` | KV 43.4 GB/GPU, mbt 8192, vllm-least-loaded, floor 512 | 32, C 4 to 3072 |
| PP4 x DP2 | `{agentx,v31w300}_pp4dp2_late_even_fl4096.yaml` | KV 43.4 GB/GPU, mbt 8192, late-binding + even split, floor 4096 | 32, C 4 to 3072 |
| PP8 x DP1 | `{agentx,v31w300}_pp8.yaml` | KV 38.8 GB/GPU, mbt 8192 | 32, C 4 to 3072 |
| TP8 | `{agentx,v31w300}_tp8.yaml` | KV 54.3 GB/GPU, k=0, mbt 8192 | 32, C 4 to 3072 |
| ideal upper bound | `{agentx,v31w300}_virtual.yaml` | ideal 8 GPUs (one device, time / 8, HBM unbounded), mbt 65536 | 36, C 4 to 5500 |

## `prefill_sched/`

Prefill tab, scheduling of the attention-DP pipelines: vLLM least-loaded, late binding, late binding + even split (floor 512). Source runs: `/home/kanzhu/m4_runs/20261209_sched/b300/runs/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| PP1 x DP8 | `{agentx,v31w300}_pp1dp8.yaml` | KV 22.5 GB/GPU, mbt 8192, vllm-least-loaded, floor 512 | 32, C 4 to 3072 |
| PP1 x DP8 | `{agentx,v31w300}_pp1dp8_late.yaml` | KV 22.5 GB/GPU, mbt 8192, late-binding, floor 512 | 32, C 4 to 3072 |
| PP1 x DP8 | `{agentx,v31w300}_pp1dp8_late_even.yaml` | KV 22.5 GB/GPU, mbt 8192, late-binding + even split, floor 512 | 32, C 4 to 3072 |
| PP2 x DP4 | `{agentx,v31w300}_pp2dp4_late.yaml` | KV 33.8 GB/GPU, mbt 8192, late-binding, floor 512 | 32, C 4 to 3072 |
| PP2 x DP4 | `{agentx,v31w300}_pp2dp4_late_even.yaml` | KV 33.8 GB/GPU, mbt 8192, late-binding + even split, floor 512 | 32, C 4 to 3072 |
| PP4 x DP2 | `{agentx,v31w300}_pp4dp2_late.yaml` | KV 43.4 GB/GPU, mbt 8192, late-binding, floor 512 | 32, C 4 to 3072 |
| PP4 x DP2 | `{agentx,v31w300}_pp4dp2_late_even.yaml` | KV 43.4 GB/GPU, mbt 8192, late-binding + even split, floor 512 | 32, C 4 to 3072 |

## `decode/`

Decode tab: 8-GPU layouts with real HBM, ideal8/32/64 references, DSpark k = 7. Source runs: `/home/kanzhu/m4_runs/20261209_norm/b300/runs/<file>_c<concurrency>`.

DCP8 batch is a hypothetical layout, priced too slow: MiniMax's DCP8 attention kernel fuses all of one request's attention in one launch, none was found for a batch, and here every compute step and exchange is a launch of its own. All four exchanges are direct NVLink writes, priced on the measured `row_all_gather`. The all-to-all of partial outputs is priced as an all-gather that sends each peer the same number of bytes. FlashInfer has a direct-write kernel for it (`decode_cp_a2a_alltoall`, profiled as `partial_output_all_to_all`); no model is priced on it yet.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| DCP8 batch | `{agentx,v31}_dcp8_batch_k7.yaml` | KV 52.4 GB/GPU, k=7, mbt 8192 | 38, C 1 to 1024 |
| DP8 attention, EP8 | `{agentx,v31}_dp8_k7.yaml` | KV 16.3 GB/GPU, k=7, mbt 8192 | 38, C 1 to 1024 |
| ideal upper bound | `{agentx,v31}_ideal32_k7.yaml` | ideal 32 GPUs (one device, time / 32, HBM unbounded), k=7, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k7.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=7, mbt 65536 | 32, C 1 to 6144 |
| ideal upper bound | `{agentx,v31}_ideal8_k7.yaml` | ideal 8 GPUs (one device, time / 8, HBM unbounded), k=7, mbt 65536 | 28, C 1 to 4096 |
| owner attention g4 | `{agentx,v31}_owner_g4_k7.yaml` | KV 47.2 GB/GPU, k=7, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k7.yaml` | KV 52.4 GB/GPU, k=7, mbt 8192 | 38, C 1 to 1024 |
| TP8 | `{agentx,v31}_tp8_k7.yaml` | KV 52.4 GB/GPU, k=7, mbt 8192 | 38, C 1 to 1024 |

## `decode_ep64/`

Decode tab: 64-GPU DP attention, EP64 with 64 redundant experts (EPLB). Source runs: `/home/kanzhu/m4_runs/20261209_norm/b300/eplb/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k7.yaml` | KV 178.8 GB/GPU, k=7, mbt 8192 | 28, C 64 to 12288 |

## `decode_depth/`

Decode tab, speculation depth k = 0..7: ideal64 and owner layouts. Source runs: `/home/kanzhu/m4_runs/20261209_depth/b300/runs/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| ideal upper bound | `{agentx,v31}_ideal64_k0.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=0, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k1chain.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=1, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k2chain.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=2, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k3chain.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=3, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k4chain.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=4, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k5chain.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=5, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k6chain.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=6, mbt 65536 | 28, C 1 to 4096 |
| ideal upper bound | `{agentx,v31}_ideal64_k7chain.yaml` | ideal 64 GPUs (one device, time / 64, HBM unbounded), k=7, mbt 65536 | 28, C 1 to 4096 |
| owner attention g4 | `{agentx,v31}_owner_g4_k0.yaml` | KV 47.2 GB/GPU, k=0, mbt 8192 | 38, C 1 to 1024 |
| owner attention g4 | `{agentx,v31}_owner_g4_k1chain.yaml` | KV 47.2 GB/GPU, k=1, mbt 8192 | 38, C 1 to 1024 |
| owner attention g4 | `{agentx,v31}_owner_g4_k2chain.yaml` | KV 47.2 GB/GPU, k=2, mbt 8192 | 38, C 1 to 1024 |
| owner attention g4 | `{agentx,v31}_owner_g4_k3chain.yaml` | KV 47.2 GB/GPU, k=3, mbt 8192 | 38, C 1 to 1024 |
| owner attention g4 | `{agentx,v31}_owner_g4_k4chain.yaml` | KV 47.2 GB/GPU, k=4, mbt 8192 | 38, C 1 to 1024 |
| owner attention g4 | `{agentx,v31}_owner_g4_k5chain.yaml` | KV 47.2 GB/GPU, k=5, mbt 8192 | 38, C 1 to 1024 |
| owner attention g4 | `{agentx,v31}_owner_g4_k6chain.yaml` | KV 47.2 GB/GPU, k=6, mbt 8192 | 38, C 1 to 1024 |
| owner attention g4 | `{agentx,v31}_owner_g4_k7chain.yaml` | KV 47.2 GB/GPU, k=7, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k0.yaml` | KV 52.4 GB/GPU, k=0, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k1chain.yaml` | KV 52.4 GB/GPU, k=1, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k2chain.yaml` | KV 52.4 GB/GPU, k=2, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k3chain.yaml` | KV 52.4 GB/GPU, k=3, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k4chain.yaml` | KV 52.4 GB/GPU, k=4, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k5chain.yaml` | KV 52.4 GB/GPU, k=5, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k6chain.yaml` | KV 52.4 GB/GPU, k=6, mbt 8192 | 38, C 1 to 1024 |
| owner attention g8 | `{agentx,v31}_owner_g8_k7chain.yaml` | KV 52.4 GB/GPU, k=7, mbt 8192 | 38, C 1 to 1024 |

## `decode_depth_ep64/`

Decode tab, speculation depth k = 0..7: EP64 + EPLB. Source runs: `/home/kanzhu/m4_runs/20261209_depth/b300/eplb/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k0.yaml` | KV 178.8 GB/GPU, k=0, mbt 8192 | 24, C 64 to 6144 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k1chain.yaml` | KV 178.8 GB/GPU, k=1, mbt 8192 | 24, C 64 to 6144 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k2chain.yaml` | KV 178.8 GB/GPU, k=2, mbt 8192 | 24, C 64 to 6144 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k3chain.yaml` | KV 178.8 GB/GPU, k=3, mbt 8192 | 24, C 64 to 6144 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k4chain.yaml` | KV 178.8 GB/GPU, k=4, mbt 8192 | 24, C 64 to 6144 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k5chain.yaml` | KV 178.8 GB/GPU, k=5, mbt 8192 | 24, C 64 to 6144 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k6chain.yaml` | KV 178.8 GB/GPU, k=6, mbt 8192 | 24, C 64 to 6144 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k7chain.yaml` | KV 178.8 GB/GPU, k=7, mbt 8192 | 24, C 64 to 6144 |

## `decode_kvinf/`

Decode tab, unbounded KV twins of the 8-GPU layouts. Source runs: `/home/kanzhu/m4_runs/20261209_kvinf/b300/runs/<file>_c<concurrency>`. DCP8 batch: see `decode/`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| DCP8 batch | `{agentx,v31}_dcp8_batch_k7.yaml` | KV unbounded, k=7, mbt 8192 | 46, C 1 to 4096 |
| DP8 attention, EP8 | `{agentx,v31}_dp8_k7.yaml` | KV unbounded, k=7, mbt 8192 | 46, C 1 to 4096 |
| owner attention g4 | `{agentx,v31}_owner_g4_k7.yaml` | KV unbounded, k=7, mbt 8192 | 46, C 1 to 4096 |
| owner attention g8 | `{agentx,v31}_owner_g8_k7.yaml` | KV unbounded, k=7, mbt 8192 | 46, C 1 to 4096 |
| TP8 | `{agentx,v31}_tp8_k7.yaml` | KV unbounded, k=7, mbt 8192 | 46, C 1 to 4096 |

## `decode_kvinf_ep64/`

Decode tab, unbounded KV twin of EP64 + EPLB. Source runs: `/home/kanzhu/m4_runs/20261209_kvinf/b300/eplb/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_dp8_ep64_r64_k7.yaml` | KV unbounded, k=7, mbt 8192 | 28, C 64 to 12288 |

## `decode_official/`

Decode tab: MiniMax's own captured graphs, DCP8 (one request) and TP7-batch. Source runs: `/scratch/kanzhu/20261207_m4_dcp_cmp/runs/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| official DCP8 | `{agentx,v31}_dcp8_k7.yaml` | KV 16.3 GB/GPU, k=7, mbt 1024 | 8, C 1 to 8 |
| official TP7-batch | `{agentx,v31}_tp7_batch_k7.yaml` | KV 51.7 GB/GPU, k=7, mbt 1024 | 26, C 1 to 128 |

## `colo/`

Colocated tab, isolated prefix cache: `iso` main sweep, `pfiso`/`pflay` prefill-only bounds, `nosrpt`, `alt` (separate prefill steps), `rr` (round-robin placement), `seed74`/`seed75` repeats. Source runs: `/home/kanzhu/m4_runs/20261226_colo2/runs/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| owner attention g4 | `alt_{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT, separate-prefill-priority | 4, C 64 to 128 |
| owner attention g8 | `alt_{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, SRPT, separate-prefill-priority | 4, C 64 to 128 |
| DP8 attention, EP8 | `iso_{agentx,v31}_dp8_m2048.yaml` | KV 16.3 GB/GPU, k=7, mbt 2048, SRPT | 8, C 32 to 256 |
| DP8 attention, EP8 | `iso_{agentx,v31}_dp8_m512.yaml` | KV 16.3 GB/GPU, k=7, mbt 512, SRPT | 8, C 32 to 256 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m1024.yaml` | KV 47.2 GB/GPU, k=7, mbt 1024, SRPT | 24, C 8 to 1536 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT | 24, C 8 to 1536 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m4096.yaml` | KV 47.2 GB/GPU, k=7, mbt 4096, SRPT | 24, C 8 to 1536 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m512.yaml` | KV 47.2 GB/GPU, k=7, mbt 512, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m1024.yaml` | KV 52.4 GB/GPU, k=7, mbt 1024, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m4096.yaml` | KV 52.4 GB/GPU, k=7, mbt 4096, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m512.yaml` | KV 52.4 GB/GPU, k=7, mbt 512, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m8192.yaml` | KV 52.4 GB/GPU, k=7, mbt 8192, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `nosrpt_{agentx,v31}_owner_g8_m1024.yaml` | KV 52.4 GB/GPU, k=7, mbt 1024, FIFO | 4, C 64 to 192 |
| owner attention g8 | `nosrpt_{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, FIFO | 4, C 64 to 192 |
| PP2 x DP4 | `pfiso_{agentx,v31}_pp2dp4_m8192.yaml` | KV 33.8 GB/GPU, mbt 8192, late-binding + even split, floor 2048 | 26, C 64 to 2048 |
| DP8 attention, EP8 | `pflay_{agentx,v31}_dp8_m8192.yaml` | KV 16.3 GB/GPU, k=0, mbt 8192 | 18, C 32 to 768 |
| owner attention g4 | `pflay_{agentx,v31}_owner_g4_m8192.yaml` | KV 47.2 GB/GPU, k=0, mbt 8192 | 18, C 32 to 768 |
| owner attention g8 | `pflay_{agentx,v31}_owner_g8_m8192.yaml` | KV 52.4 GB/GPU, k=0, mbt 8192 | 18, C 32 to 768 |
| DP8 attention, EP8 | `rr_{agentx,v31}_dp8_m2048.yaml` | KV 16.3 GB/GPU, k=7, mbt 2048, SRPT, round-robin | 4, C 64 to 128 |
| owner attention g4 | `rr_{agentx,v31}_owner_g4_m1024.yaml` | KV 47.2 GB/GPU, k=7, mbt 1024, SRPT, round-robin | 6, C 64 to 256 |
| owner attention g4 | `rr_{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT, round-robin | 6, C 64 to 256 |
| owner attention g4 | `seed74_{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT, seed 74 | 2, C 96 to 96 |
| owner attention g8 | `seed74_{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, SRPT, seed 74 | 4, C 96 to 192 |
| owner attention g4 | `seed75_{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT, seed 75 | 2, C 96 to 96 |
| owner attention g8 | `seed75_{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, SRPT, seed 75 | 4, C 96 to 192 |

## `colo_mbt/`

Colocated tab, isolated prefix cache: step token budget (mbt) sweep. Source runs: `/home/kanzhu/m4_runs/20261226_colo2/runs2/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m1024.yaml` | KV 47.2 GB/GPU, k=7, mbt 1024, SRPT | 12, C 12 to 56 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m128.yaml` | KV 47.2 GB/GPU, k=7, mbt 128, SRPT | 12, C 12 to 56 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT | 12, C 12 to 56 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m256.yaml` | KV 47.2 GB/GPU, k=7, mbt 256, SRPT | 12, C 12 to 56 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m384.yaml` | KV 47.2 GB/GPU, k=7, mbt 384, SRPT | 12, C 12 to 56 |
| owner attention g4 | `iso_{agentx,v31}_owner_g4_m512.yaml` | KV 47.2 GB/GPU, k=7, mbt 512, SRPT | 12, C 12 to 56 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m1024.yaml` | KV 52.4 GB/GPU, k=7, mbt 1024, SRPT | 12, C 12 to 56 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m128.yaml` | KV 52.4 GB/GPU, k=7, mbt 128, SRPT | 12, C 12 to 56 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, SRPT | 12, C 12 to 56 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m256.yaml` | KV 52.4 GB/GPU, k=7, mbt 256, SRPT | 12, C 12 to 56 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m384.yaml` | KV 52.4 GB/GPU, k=7, mbt 384, SRPT | 12, C 12 to 56 |
| owner attention g8 | `iso_{agentx,v31}_owner_g8_m512.yaml` | KV 52.4 GB/GPU, k=7, mbt 512, SRPT | 12, C 12 to 56 |

## `colo_real/`

Colocated tab, memory: the real DRAM + SSD tiers. Source runs: `/home/kanzhu/m4_runs/20261226_colo2/runs3/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| owner attention g4 | `real_{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT | 8, C 16 to 192 |
| owner attention g4 | `real_{agentx,v31}_owner_g4_m512.yaml` | KV 47.2 GB/GPU, k=7, mbt 512, SRPT | 8, C 16 to 192 |
| owner attention g8 | `real_{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, SRPT | 8, C 16 to 192 |
| owner attention g8 | `real_{agentx,v31}_owner_g8_m512.yaml` | KV 52.4 GB/GPU, k=7, mbt 512, SRPT | 8, C 16 to 192 |

## `colo_ep64/`

Colocated runs of the overview comparison: EP64 + EPLB and the 8-GPU layouts, real tiers. Source runs: `/home/kanzhu/m4_runs/20261209_colo/runs/<file>_c<concurrency>`.

| Deployment | File | Settings | Load points |
|---|---|---|---|
| DP8 attention, EP8 | `{agentx,v31}_dp8_m2048.yaml` | KV 16.3 GB/GPU, k=7, mbt 2048, SRPT | 4, C 64 to 256 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_ep64_m1024.yaml` | KV 178.8 GB/GPU, k=7, mbt 1024, SRPT | 21, C 64 to 12288 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_ep64_m2048.yaml` | KV 178.8 GB/GPU, k=7, mbt 2048, SRPT | 21, C 64 to 12288 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_ep64_m256.yaml` | KV 178.8 GB/GPU, k=7, mbt 256, SRPT | 21, C 64 to 12288 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_ep64_m384.yaml` | KV 178.8 GB/GPU, k=7, mbt 384, SRPT | 21, C 64 to 12288 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_ep64_m4096.yaml` | KV 178.8 GB/GPU, k=7, mbt 4096, SRPT | 21, C 64 to 12288 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_ep64_m512.yaml` | KV 178.8 GB/GPU, k=7, mbt 512, SRPT | 21, C 64 to 12288 |
| DP64 attention, EP64 + 64 redundant | `{agentx,v31}_ep64_m8192.yaml` | KV 178.8 GB/GPU, k=7, mbt 8192, SRPT | 21, C 64 to 12288 |
| owner attention g4 | `{agentx,v31}_owner_g4_m1024.yaml` | KV 47.2 GB/GPU, k=7, mbt 1024, SRPT | 24, C 8 to 1536 |
| owner attention g4 | `{agentx,v31}_owner_g4_m2048.yaml` | KV 47.2 GB/GPU, k=7, mbt 2048, SRPT | 24, C 8 to 1536 |
| owner attention g4 | `{agentx,v31}_owner_g4_m4096.yaml` | KV 47.2 GB/GPU, k=7, mbt 4096, SRPT | 24, C 8 to 1536 |
| owner attention g4 | `{agentx,v31}_owner_g4_m512.yaml` | KV 47.2 GB/GPU, k=7, mbt 512, SRPT | 24, C 8 to 1536 |
| owner attention g4 | `{agentx,v31}_owner_g4_m8192.yaml` | KV 47.2 GB/GPU, k=7, mbt 8192, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `{agentx,v31}_owner_g8_m1024.yaml` | KV 52.4 GB/GPU, k=7, mbt 1024, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `{agentx,v31}_owner_g8_m2048.yaml` | KV 52.4 GB/GPU, k=7, mbt 2048, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `{agentx,v31}_owner_g8_m4096.yaml` | KV 52.4 GB/GPU, k=7, mbt 4096, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `{agentx,v31}_owner_g8_m512.yaml` | KV 52.4 GB/GPU, k=7, mbt 512, SRPT | 24, C 8 to 1536 |
| owner attention g8 | `{agentx,v31}_owner_g8_m8192.yaml` | KV 52.4 GB/GPU, k=7, mbt 8192, SRPT | 24, C 8 to 1536 |

## What differs from the source runs

- MegaMoE is priced by the 3D model (busiest rank, group fill, least-loaded rank) instead of the equal split.
- A request that shares another session's prefix is placed by that session's cache too, and tier reads that landed are
  admitted under the force-schedule bound. AgentX on DP8 changes most (prefill at C 768: +12.8% req/s with MegaMoE priced
  as before).
- `pending_order: shortest-prefill-first` is written out in the colocated presets; `srpt: true` used to imply it.
- The official DCP8 and TP7-batch graphs run on the `speculative` worker, which computes the first token in a graph step
  of its own.
- Every step is priced eager (`cudagraph_capture_sizes: []`). The study prices a deployment no engine runs, so nothing says which
  CUDA graphs it would have. This is an assumption: an engine with graphs pads small decode batches, so they look cheaper here.
- Keys whose rejected values were dropped (`moe_path`, `nvfp4_shared_expert`, `index_format`, ...) do not exist; every source
  run used the only remaining value.

## Not expressible on this branch

- Context-parallel prefill handing off to an owner-attention decode pool (`minimax_m4_b300_cp_prefill_owner_pd.yaml` on
  branch `minimax-m4`): deployment `pd` takes a pipeline prefill pool with a speculative decode pool, or its few wired
  pairs, and CP-TP is neither. Both halves run alone (`prefill/{trace}_cp*`, `decode/{trace}_owner_g8_k7`). The report's PD
  tab has no such pair: it combines separate prefill and decode runs, all of which are here.
- Scheduler versions the report's history lists from B200 runs, whose code was not ported: even split without late
  binding (a config error), binding to a rank before queueing, late binding v1 to v5, and v7 (split by predicted step
  time). The other two history entries, the per-rank floor and the low-load budget, are the keys
  `min_microbatch_tokens` and `load_budget_*`.
- Colocated bounds the report computes without a run: a second weight copy for prefill, prefill spread over the owner
  groups, and decode on a pipeline (`minimax_m4_pp` is prefill only).

The report's B200 columns use the same deployments with B200 kernels; this branch has no presets for them.

## `pd/`

Prefill/decode disaggregation: one PP2 x DP4 prefill (KV 33.8 GB/GPU, mbt 8192, 600 GB DRAM + 2 TB SSD per GPU) hands
each round to one DSpark k=7 decode. 12 presets for checking the pairings, not load studies: one replica a side, C 16.
They are not converted from the study's runs and are not among the 262 above. No result has been published from them.

| Decode | File | Settings |
|---|---|---|
| owner attention g8 | `v31w300_pp2dp4_owner_g8_{fixed,late}{,_wb}.yaml` | KV 52.4 GB/GPU, mbt 2048 |
| DP8 attention, EP8 | `v31w300_pp2dp4_dp8_{fixed,late}{,_wb}.yaml` | KV 16.3 GB/GPU, mbt 2048 |
| DP64 attention, EP64, 64 redundant experts | `v31w300_pp2dp4_ep64_{fixed,late}{,_wb}.yaml` | KV 178.8 GB/GPU, mbt 8192 |

`fixed` keeps a session on its prefill rank, `late` binds it late with the even rank split; `_wb` writes each finished
round back into the prefill's DRAM tier (`writeback_target: sticky-prefill`).

What these runs leave out or approximate:

- The DSpark draft window is state the decode builds itself; the prefill does not send it. Not priced: moving it (2,048
  tokens x 5,120 B, about 10.5 MB a request), the draft context commit on the decode for up to 2,048 rows, and getting
  the target layers' features that commit needs, which the prefill does not send either.
- Late binding moves a session's retained context between a stage's ranks at no cost, HBM copies included.
- Cross-node KV links use the NVIDIA H200 infiniband rows as a proxy (`inter_profile_gpu`): B300 has no measured
  `p2p_inter` rows.
