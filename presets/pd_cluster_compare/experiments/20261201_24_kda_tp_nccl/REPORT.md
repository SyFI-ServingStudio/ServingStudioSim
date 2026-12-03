# KDA tensor-parallel comm priced with NCCL broadcast / reduce (2026-12-01)

Branch `kda-tp-nccl` (worktree `wt-kda-tp-nccl`, off pd-cluster 975bee01; commits 27e1fd25 profiling, f6639dd5 timing+op). Not merged.

## Result
- The KDA-TP group legs now take the faster of the MNNVL one-shot rows (lamport/pull) and NCCL one-root broadcast (input) / sum-reduce (output). One owner holding the chunk: NCCL wins from ~1k rows at b=8 and ~2-4k rows at b=4; **never at b=2** (MNNVL faster at every size, 64..32768 rows).
- 34-layer "KDA TP 通信" at an 8k chunk: TP8 41.85 -> **9.32 ms**, TP4 18.57 -> **9.30**, TP2 6.78 (unchanged). TP8 KDA 63.8 -> 31.3 ms; whole KDA layers 124.2 -> 91.6 ms. TP8 is now the cheapest TP for chunks >= 4k (KDA 17.4 / 31.3 / 114.8 ms at 4k / 8k / 32k vs TP4 21.1 / 38.8 / 140.1).
- TP2 plateau (6.78 ms flat for chunk >= 8192) **confirmed as an under-price, and fixed**. It was not the linear off-grid extension: the per-rank axis of the MNNVL grid stops at 8192, and an owner-only call past it (total = C + 8 padding rows, max = C) has no feasible corner at b=2 ((16384, 8192) is infeasible: 8192 x 2 <= 16384), so Cache2DLinear fell back to the nearest surviving cell, the 8192-row value. TP4/TP8 had feasible ragged corners and slope-extrapolated. Measured single-owner MNNVL rows at 16384/32768 (this job) are linear in rows (b2 gather pull 96 / 184 / 358 us at 8k / 16k / 32k). Fix: a member past 8192 rows is billed as ceil(rows/8192) launches of ceil(rows/k) rows each. TP2 comm now 13.56 / 26.72 ms at 16k / 32k (direct measured rows would give 12.8 / 24.7: the launch model is 6-8% high).

## Measurements (B200, Slurm 26255 b=2, 26256 b=4, 26257 b=8, 2026-12-01)
- `nccl_reduce` (new kind) b=2/4/8 and `nccl_broadcast` b=2/4 (b=8 existed): 47 sizes 1 KiB-8 GiB each, 0 failures; merged into `wt-kda-tp-nccl/profiling/profile.db` (backup before merge: `profile_before_merge.db`). Single-owner MNNVL rows at 8192/16384/32768 rows for row_all_gather / moe_ep_reduce_scatter x lamport/pull x b=2/4/8: in `fill_b{2,4,8}.db` only (off-grid, not merged).
- Host env: torch 2.10.0+cu128, NCCL 2.27.5, CUDA 12.8, driver 620.70; no NCCL_* env set. NVLS: NCCL has no NVLS algorithm for Broadcast or Reduce (NVLS covers AllReduce / AllGather / ReduceScatter), so NCCL_NVLS_ENABLE does not apply; these are ring/tree numbers. NCCL_DEBUG did not reach the workers, so the chosen algorithm is not logged.
- NCCL floor ~25 us per call (b=2..8) vs ~5 us for MNNVL, hence MNNVL keeps small chunks.

### Per-size single-owner leg times (us), C rows x 4096 bf16 on one owner
| b | C rows | MB | AG lamport | AG pull | NCCL bcast | RS lamport | RS pull | NCCL reduce | best in / out |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 64 | 0.5 | 5.1 | 9.4 | 25.1 | 5.6 | 10.8 | 24.0 | mnnvl / mnnvl |
| 2 | 256 | 2 | 6.4 | 11.2 | 29.3 | 7.2 | 12.8 | 31.3 | mnnvl / mnnvl |
| 2 | 1024 | 8 | 15.1 | 19.2 | 45.8 | 15.0 | 22.1 | 42.9 | mnnvl / mnnvl |
| 2 | 4096 | 32 | 52.0 | 52.3 | 78.7 | 56.9 | 57.4 | 76.5 | mnnvl / mnnvl |
| 2 | 8192 | 64 | 105.1 | 95.9 | 127.1 | 109.7 | 103.6 | 124.5 | mnnvl / mnnvl |
| 2 | 16384 | 128 | 202.0 | 183.9 | 220.1 | 212.8 | 191.6 | 214.9 | mnnvl / mnnvl |
| 2 | 32768 | 256 | 400.2 | 358.1 | 407.3 | 418.7 | 368.8 | 402.3 | mnnvl / mnnvl |
| 4 | 64 | 0.5 | 5.9 | 11.6 | 26.3 | 6.1 | 12.1 | 26.3 | mnnvl / mnnvl |
| 4 | 256 | 2 | 12.1 | 17.6 | 33.6 | 10.3 | 17.5 | 33.0 | mnnvl / mnnvl |
| 4 | 1024 | 8 | 38.1 | 42.2 | 46.8 | 35.5 | 42.4 | 43.8 | mnnvl / mnnvl |
| 4 | 4096 | 32 | 144.0 | 139.9 | 87.0 | 141.3 | 141.5 | 82.0 | nccl / nccl |
| 4 | 8192 | 64 | 288.9 | 268.4 | 139.3 | 281.6 | 277.5 | 133.7 | nccl / nccl |
| 4 | 16384 | 128 | 572.9 | 531.1 | 234.8 | 560.9 | 529.8 | 231.7 | nccl / nccl |
| 4 | 32768 | 256 | 1141.3 | 1045.8 | 430.8 | 1120.0 | 1053.4 | 429.4 | nccl / nccl |
| 8 | 64 | 0.5 | 8.8 | 14.8 | 28.4 | 7.8 | 14.1 | 27.9 | mnnvl / mnnvl |
| 8 | 256 | 2 | 23.8 | 28.6 | 33.6 | 20.9 | 28.0 | 32.9 | mnnvl / mnnvl |
| 8 | 1024 | 8 | 86.0 | 86.6 | 47.4 | 82.3 | 84.8 | 44.5 | nccl / nccl |
| 8 | 4096 | 32 | 338.9 | 315.4 | 87.9 | 328.2 | 311.5 | 82.5 | nccl / nccl |
| 8 | 8192 | 64 | 681.7 | 616.4 | 139.2 | 654.8 | 613.3 | 133.6 | nccl / nccl |
| 8 | 16384 | 128 | 1365.3 | 1233.8 | 236.8 | 1310.1 | 1219.3 | 233.0 | nccl / nccl |
| 8 | 32768 | 256 | 2733.3 | 2436.6 | 433.0 | 2614.1 | 2417.8 | 428.6 | nccl / nccl |

## Old vs new KDAS (timing-predict, colo ladder-top arch, DSA CP off, prefix 0; ms over the 34 KDA layers)
old = pd-cluster 975bee01 + profile.db before merge (reproduces the page's KDAS exactly for tp1..tp8 and cp). new = kda-tp-nccl.
"KDA" = projection GEMMs + chunk_prefill + other KDA kernels + TP comm; "layer total" adds mHC, FFN/shared expert and MoE.

| chunk | TP | comm old | comm new | KDA old | KDA new | layer total old | layer total new |
|---|---|---|---|---|---|---|---|
| 1024 | 2 | 1.48 | **1.48** | 8.24 | 8.24 | 24.50 | 24.50 |
| 1024 | 4 | 3.59 | **3.59** | 8.25 | 8.25 | 24.51 | 24.51 |
| 1024 | 8 | 8.44 | **8.40** | 12.40 | 12.36 | 28.65 | 28.62 |
| 1024 | 1 (ref) | – | – | 10.48 | 10.48 | 26.74 | 26.74 |
| 2048 | 2 | 2.51 | **2.51** | 14.61 | 14.61 | 42.86 | 42.86 |
| 2048 | 4 | 6.79 | **6.79** | 15.10 | 15.10 | 43.35 | 43.35 |
| 2048 | 8 | 16.02 | **14.79** | 22.48 | 21.25 | 50.73 | 49.50 |
| 2048 | 1 (ref) | – | – | 19.47 | 19.47 | 47.72 | 47.72 |
| 4096 | 2 | 3.70 | **3.70** | 26.75 | 26.75 | 58.59 | 58.59 |
| 4096 | 4 | 9.57 | **5.77** | 24.85 | 21.05 | 56.69 | 52.89 |
| 4096 | 8 | 21.34 | **5.84** | 32.94 | 17.44 | 64.79 | 49.28 |
| 4096 | 1 (ref) | – | – | 38.38 | 38.38 | 70.22 | 70.22 |
| 8192 | 2 | 6.78 | **6.78** | 51.50 | 51.50 | 111.87 | 111.87 |
| 8192 | 4 | 18.57 | **9.30** | 48.09 | 38.81 | 108.46 | 99.19 |
| 8192 | 8 | 41.85 | **9.32** | 63.79 | 31.26 | 124.16 | 91.63 |
| 8192 | 1 (ref) | – | – | 77.65 | 77.65 | 138.02 | 138.02 |
| 12288 | 2 | 6.78 | **10.52** | 73.35 | 77.09 | 163.30 | 167.04 |
| 12288 | 4 | 27.89 | **12.68** | 72.18 | 56.97 | 162.12 | 146.92 |
| 12288 | 8 | 61.57 | **12.66** | 94.17 | 45.26 | 184.11 | 135.21 |
| 12288 | 1 (ref) | – | – | 113.78 | 113.78 | 203.73 | 203.73 |
| 16384 | 2 | 6.78 | **13.56** | 96.44 | 103.22 | 214.56 | 221.34 |
| 16384 | 4 | 37.19 | **15.88** | 96.06 | 74.75 | 214.18 | 192.87 |
| 16384 | 8 | 81.31 | **16.01** | 124.15 | 58.85 | 242.27 | 176.97 |
| 16384 | 1 (ref) | – | – | 148.67 | 148.67 | 266.79 | 266.79 |
| 24576 | 2 | 6.78 | **20.24** | 140.13 | 153.59 | 316.29 | 329.76 |
| 24576 | 4 | 52.01 | **22.55** | 139.69 | 110.23 | 315.85 | 286.39 |
| 24576 | 8 | 123.12 | **22.53** | 187.38 | 86.80 | 363.55 | 262.97 |
| 24576 | 1 (ref) | – | – | 226.37 | 226.37 | 402.54 | 402.54 |
| 32768 | 2 | 6.78 | **26.72** | 184.82 | 204.75 | 418.24 | 438.17 |
| 32768 | 4 | 66.85 | **29.27** | 177.72 | 140.14 | 411.14 | 373.56 |
| 32768 | 8 | 164.88 | **29.34** | 250.35 | 114.81 | 483.77 | 348.23 |
| 32768 | 1 (ref) | – | – | 301.69 | 301.69 | 535.11 | 535.11 |

## How the NCCL leg is priced
- Slots per leg: MNNVL (`attn_tp_input_all_gather` / `attn_tp_output_reduce_scatter`) and NCCL (`attn_tp_input_broadcast` / `attn_tp_output_reduce`); the slower one is filled with zero, so the tree shows which kernel runs. Tie or an NCCL MISS keeps MNNVL; an idle group keeps its old MNNVL idle price.
- NCCL = one grouped call over the members' total bytes. In these cases idle DP ranks carry 8 padding rows (dflash2), so member_rows are [C, 8, ..., 8]: summing one call per root would add 7 x ~25 us of launch floors (first attempt, rejected). Exact for one owner; an estimate for several roots.

## Other users of these legs
- Only `glm53_flash_vllm_fp8_dp_attn_ep_moe.rs` builds GroupGatherScatter (archs `glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`, phase-switched dflash2).
- KDA TP2 (pd-cluster D side, bigsweep 20261129_23 preset kda_tp_gpus 2, mbt 8192; colocated CP-TP2): **no change** while every member holds <= 8192 rows. NCCL never wins at b=2 (single owner or [r, r]), and the launch split only starts past 8192 rows. Shown by the identical TP2 KDAS rows up to 8k; the sims themselves were not rerun.
- TP4/TP8 with large single-owner chunks (phase-switched smoke kda_tp_gpus 8, the KDA 并行 page) get cheaper as above.

## Page data
- New KDAS: `KDAS_page.json` (= `new/kda_page.json`, same format as `/*KDAS*/`).
- Side finding: rerunning the unchanged `postpass_affine.py` also changes agin/agout "CP all-gather" at 3072/6144/12288/24576 (e.g. agout 24576: 82.64 -> 58.46 ms). The page's kda_page.json predates the NCCL AG points of job 25817 (`ag_widths_25817.json`), so its A/B rows at those chunks were stale. The new KDAS includes the current values.
- KDMIX (`/*KDMIX*/`): `new/KDMIX_page.json`. 4 of 6 runs rerun with the new KDAS (run dirs: 20261126_18_unified_kernels/runs/colo_v31/c{512,1024}_b2 and 20261126_25_colo_chunk/runs/colo_v31/c512_b2_mbt{2048,1024}; matched by reproducing the page's c512_b2 line exactly). c1024_b2_mbt{2048,1024} raw cost_logs are no longer on disk, so they keep their old values (`_src` field). Their chunks are <= 2k, where only TP8 moves and only slightly (c512 mbt2048 TP8 4.54 -> 4.45). Whole-layer s per 1M prefill tok, mbt8192 c512: TP4 10.84 -> 10.22, TP8 12.35 -> 10.07, iter_best 7.19 -> 7.05; c1024: TP8 10.85 -> 8.88, iter_best 7.01 -> 6.81.
- Caution: the KDMIX script writes its JSON under $KDA_D. A probe with KDA_D set to the 20261126_39 dir rewrote `20261126_39_kda_schemes_dense/kda_mix_iter2_c512_b2.json` with identical inputs, so the content is the same.

## Files
work_*.json / fill.sh / fill_b*.log (Slurm), table_sizes.py, {old,new}_kda_*.json + cases (timing-predict configs), {old,new}/out_* (runs), extract.py / postpass_affine.py / kda_mix_iter2.py (copies of the 39 scripts parameterized by dir).

## Tests
`just test-cpu` green on f6639dd5 (see progress.md). New unit tests in op/comm/fixed_exchange.rs (leaf layout, launch split, grouped NCCL, faster-slot choice).
