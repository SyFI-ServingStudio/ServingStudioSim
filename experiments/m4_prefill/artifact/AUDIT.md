# m4-study page audit (v9): number -> source and caliber

Page (v10): https://insights.kanzhu.dev/a/minimax-m4-study/ . Source: `v3/body.html`, `v3/app.js`, `data.json`
(rebuilt by `extract_v2.py && add_hybrid.py && build3.py`). Window = 1-3 h unless stated.

## Calibers (one meaning, one number)

| Quantity | Caliber | Source |
| --- | --- | --- |
| per-GPU req/s, TTFT (p50/p90/p99), busy | step1 work point: 1-3 h window, 1 s point linearly interpolated between the two C by `weight_hi`, saturation = `summarize.select` C | non-hybrid: `wt-m4-method/logs/20261204_method/step1/operating_points.csv`; ideal: `step1/ideal_points.csv` |
| actual-computed prefill tok/s ("实际计算 prefill tok/s（含 miss 重算）") | same work point, `actual_prefill_tok_s_gpu` interpolated from `step1/curves.csv` (ideal: `ideal_curves.csv`) with the same weight; interpolation of req/s reproduces `operating_points.csv` (assert in `add_hybrid.py`) | `add_hybrid.py` -> `D.ops` |
| tokens computed per request | tok/s ÷ req/s (shown in table and tooltips) | derived |
| PP x DP hybrids and same-library PP8 | **scheduler v6** (wt-m4-ppsched 6daf59dd; per-rank floor = max_batch_tokens/dp; PP2xDP4 = pp2dp4_late_even_fl2048, PP4xDP2 = pp4dp2_late_even_fl4096), DB db8all, same work-point protocol; same-library PP8 and the base layouts keep the round-5 runs (unchanged) | v6: `wt-m4-pphybrid/logs/20261205_pphybrid/results_v6_floor/operating_points.csv`; PP8 and base: `snapshots/r5/results_hybrid_r5/operating_points.csv` -> `D.hyb` |
| R0, R2-R6, kernel breakdown, efficiency matrix | Analyzer whole-run window (includes 0-1 h warm-up and tail), unit GPU·s/1M prefill token, at the efficiency point C (hybrid 1 s point: nearer end of the C bracket by `weight_hi`; both late+even layouts: c384 at 1 s, c640 at saturation) | non-hybrid: `wt-m4-pricing/.../optimality_prefill/db8/{rungs,kinds,locations}.csv`; late+even: `snapshots/r5/opt_r5/{rungs,kinds,locations}.csv` (unlocked); PP2xDP4 base saturation c768: `opt_r3/` (not a late variant, unchanged) |
| ideal | packed complete requests, 65,536 rows, infinite HBM (pricing column of `ideal_points.csv`); upper-bound reference | `step1/ideal_points.csv` |

Two PP8 lanes are kept apart in labels: "PP8（db7 step1）" (step1 run, req/s 2.027 / 2.569) in the deployment comparison, and
"PP8（同库 db8all）" (2.058 / 2.608) used only as the reference for hybrids. Hybrid claims compare only against the same-library PP8.
DP8 has a single copy (db7 step1). Analyzer R0 of PP8 is identical in both lanes (111.10 / 90.13).

## Numbers in prose

| Text | Value | Source / check |
| --- | --- | --- |
| PP8 req/s 1 s / sat (db7 step1) | 2.027 / 2.569 | step1 operating_points |
| DP8 req/s 1 s / sat | 0.388 / 2.520 | step1 operating_points; sat TTFT p50/p90/p99 54 / 88 / 142 s from `headline_ttft_db7.csv` / step1 |
| CP-TP 1 s range 1.115-1.345; sat 1.411-2.125; TP8 0.768 / 1.157; owner g4/g8 | step1 operating_points |
| ideal req/s 2.856 / 3.240 | `ideal_points.csv` (TraceLab columns not quoted in prose) |
| same-library PP8 2.058 / 2.608 | results_hybrid_r5 (pp8 rows) |
| PP2xDP4 late+even 2.334 / 3.256 (+13.4% / +24.9%) | results_hybrid_r5 (2.334 / 2.058; 3.256 / 2.608) |
| PP4xDP2 late+even 2.192 / 3.032 (+6.5% / +16.3%) | results_hybrid_r5 |
| PP2xDP4 base 1 s 1.129, sat 2.788; PP4xDP2 base 1 s 1.816, sat 2.725 | results_hybrid_r5 (base rows) |
| saturation: late == late+even (identical rows, even split not triggered) | results_hybrid_r5 (pp2dp4_late vs _late_even c640, pp4dp2 likewise) |
| saturation late TTFT p50 1.56 / 1.41 s, p99 125.2 / 204.8 s (PP2xDP4 / PP4xDP2); cause under investigation | results_hybrid_r5 |
| R0 1 s: PP2xDP4 late+even 101.1 (c384), PP4xDP2 late+even 101.9 (c384), PP8 111.1 (c352) | opt_r5 rungs / db8 rungs |
| R0 sat: PP2xDP4 late+even 72.2 (c640), PP4xDP2 late+even 78.5 (c640), PP2xDP4 base 71.0 (c768, opt_r3), PP8 90.1 (c512), DP8 74.1 (c1536), ideal 68.5 (c598) | Analyzer |
| imbalance sat PP2xDP4 late+even 3.8, base 3.2 | opt_r5 / opt_r3 rungs |
| MegaMoE R4a / observed: sat PP2xDP4 late+even 0.96, base 0.96, PP4xDP2 late+even 0.86; 1 s 0.63 / 0.59 | opt_r5 / opt_r3 kinds |
| memory fit (B300) PP4xDP2 203.0 / 40.17 GB, PP2xDP4 212.3 / 30.92, PP8 207.0 / 36.16, PP4xDP1 393.9 | `wt-m4-pphybrid/.../memory.py` (earlier hybrid lane; geometry-only, not round dependent) |
| TP8 indexer section (1e) | separate db8 lane `wt-m4-idxsplit`; its replicated req/s (0.8505 / 1.1724) are a different run set from 1a's TP8 (0.768 / 1.157), not interchangeable |

## Charts and tables

| Element | Metric / caliber | Notes |
| --- | --- | --- |
| overview scatter `ov_sc` | y = work-point req/s, x = TTFT p50 of the same lane; tooltip shows R0 (Analyzer) | hybrids = round 5 |
| 1a bar `pf_cmp` | default req/s; TTFT (log, p50/p90/p99); R0; actual-computed tok/s | one series per deployment (legend toggles bars); hybrids without Analyzer are translucent bars |
| 1a table `t_eff` | sorted by req/s (ideal first, best real deployment bold); columns req/s, TTFT, actual-computed tok/s, tokens per request, R0, R2-R6 | second table = hybrid variants without Analyzer (even / late / base 1 s / same-library PP8) |
| 1b `pf_bd`, `pf_heat`, `pf_detail` | Analyzer, hybrids = round 5 (EP column says "第 5 轮") | |
| 1b' `pf_db8` | db7 vs db8 pricing; hybrids excluded (no db7 rows) | |
| 1c `f_eff`, 1d `pf_wf`, `t_moe` | Analyzer; hybrids included via `D.eff` | tok/s removed from tooltips |
| decode, kernel, method tabs | unchanged, not touched by this audit | |

Removed: all `1e6 / R0` throughput, the stand-alone hybrid section and its old round numbers.

## Structure

Tabs: 0 概览, 1 Prefill (1a 部署对比, 1b Kernel breakdown, 1b' db7 → db8, 1c 效率阶梯, 1d 原因, 1e TP8 indexer), 2 Decode, 3 Kernel 优化, 4 方法与假设, 5 进行中 / 待决定.
Hybrids have no own section: result in 1a (chart, table, conclusion), reasons in 1d, Analyzer in 1b/1c.
Chart rules checked in a real browser: hover tooltip with value and context, clickable legend, `main` max-width 80rem, one chart per full-width row, log axis for TTFT, `.seg` buttons for metric / point / trace.

## Kernel bar (1b `pf_bd`): horizontal stacked bars with achieved throughput

Chart: one bar per PP8, DP8, PP2xDP4 late+even, PP4xDP2 late+even, ideal; segments = Analyzer category R2 (observed minus routing
imbalance) + imbalance (R1-R2) + idle (R0-R1), so each bar total = R0. Points: 1 s (c352 / c64 / c384 / c384 / c527) and saturation
(c512 / c1536 / c640 / c640 / c598). Replaces the old vertical rung chart (rung and "÷ ideal" controls removed; the efficiency heat table
and kernel detail below keep the R4a / R5 / R6 numbers).

FLOP source (`flops_extract.py`, run after `add_hybrid.py`, before `build3.py`; writes `data.json["flops"]`, `["peaks"]`):
- Analyzer payload `payloads/optimality_waterfall.json` -> `aggregate_kernel_ladders[cluster].kernels[].necessary_work` (model.work labeler):
  `min_flops` per location, summed per category, times `1e6 / summary.prefill_tokens` = FLOPs per 1M prefill tokens. Category map = `reduce.py`.
- Snapshot dirs: db8 non-hybrid and ideal `/scratch/kanzhu/m4_optprefill_20261205/db8_snap_sus`; late+even `/scratch/kanzhu/20261205_m4_pphybrid/snap_r5`;
  PP2xDP4 base c768 `snap_r3`.
- MegaMoE leaves report `min_flops = 0` but `compute_gpu_s`; FLOPs = `compute_gpu_s` x FP8 dense peak (Analyzer rule: MXFP8 activations x MXFP4 weights run at the FP8 rate).
- Achieved TFLOPS = category FLOPs / category R2 seconds (moe, gemm, attention, indexer). Whole-bar average = (moe+gemm+attn+idx FLOPs) / R0;
  kernel-only average = same FLOPs / (R0 - idle - imbalance). These are necessary FLOPs (redundant work excluded), a lower bound on executed FLOPs.
- "other" (norm / rope / KV write / activation) has no tensor FLOPs; its necessary bytes are not usable (norm leaves report ~0 B), so it shows
  TB/s = R5 x 8 TB/s / R2 (R5 = bytes / HBM peak for memory leaves; approximate, marked in the tooltip).
- PP8: Analyzer cannot give per-location necessary work (caveat "semantic map mismatch" for stages 1-7), so `necessary_work` is missing. GEMM only is
  derived as R5 x FP8 peak / R2 (valid because GEMM R5 is the compute limit and equals min_flops/peak on the other bars, 13.65-13.66 GPU-s everywhere);
  MegaMoE (R5 22.3 vs 16.3 elsewhere, memory leaves mixed in), attention, indexer are n/a, and the PP8 bar average TFLOPS is n/a.
- Peaks: Analyzer matched `B200-SXM-180GB` (run_meta GPU = NVIDIA B200, `gpu/spec.json`): FP8 dense 4500 TFLOPS, HBM 8 TB/s. Percent-of-peak is against these,
  not B300 (the sim runs were charged with the B200 spec).

Checks:
- Bar totals (stack sum in the rendered chart option, read in headless chromium) vs `rungs.csv` R0 (unlocked): 10 bars, max relative diff 1e-15 (the
  ones in opt_r5: 101.0775, 101.8635, 72.20, 78.51 match the CSV exactly).
- GEMM FLOPs 61.4 PFLOP / 1M token on ideal, DP8, PP2xDP4 late+even (same workload, layout independent); min_flops/4500 TFLOPS = R5 for GEMM (2564 vs 2564 TFLOPS).
- MegaMoE formula check from `model/config/minimax_m4.json`: 64 MoE layers x 2 x 3 x 7168 x 5120 x (4 routed + 1 shared) = 70.46 PFLOP/1M token,
  + gate 2 x 7168 x 384 x 64 = 0.35 PFLOP -> 70.81; page value for ideal c598 70.8. Other bars are 73.0-73.5 (up to +3.8%); cause not verified.
- Headless render at 1500 px: main 1280 px (80rem), chart 1216 px wide, no console errors; legend toggles, hover tooltips and click-to-detail still bound.
  Screenshots `shots/pf_bd_kernelbar_{ttft,sat,hover}.png`.

## v12 (2026-12-06 02:50 SGT): EP8 k0 decode R6/R7
- dec_rungs now carries R6/R7 for ep8_agentx_{tp8,owner_g4,owner_g8}_full_k0_c64 (rerun with logs_decode_kv_lens in a scratch copy of the frozen step2 runtime; decode_tokens and R0 bit-identical).
  Source: optimality_decode/{rungs,kinds,locations}.csv, README "k0 的 R6/R7 补齐", analyze_k0_kvlens.log. The "没有产出" item for these points became a paragraph with the numbers.
- Build order: extract_v2.py, add_hybrid.py, flops_extract.py, build3.py (skipping flops_extract.py drops data.json["flops"]).
- v13 (03:30 SGT): indexer section: wm_i133 frozen (merge row), db8 8192-row gap explained (sustained timing, power-cap downclock of score). Source: x-indexer/prefill/versions/{wm_i133,db8-gap-probe}/REPORT.md.

## Round v6 (scheduler v6 hybrids, TraceLab 6 h looped, cost table, DP=EP labels)

Hybrids: `add_hybrid.py` now writes D.hyb = same-library PP8 + base PP2xDP4/PP4xDP2 (r5 base rows) + v6 rows (`results_v6_floor`, fl2048 / fl4096), page layout keys
`pp2dp4_late_even` / `pp4dp2_late_even` kept for the v6 rows (names "PP2×DP4（v6）"). The even / late variants of round 5 are gone from page and data.
Analyzer: `opt_v6/{rungs,kinds,locations}.csv` (snapshots `/scratch/kanzhu/20261205_m4_pphybrid/snap_v6`), 1 s point = nearer end of the c416/c448 bracket
(PP2xDP4 weight 0.655 -> c448, R0 87.40; PP4xDP2 weight 0.278 -> c416, R0 94.44), saturation c640 (71.84) / c576 (78.50); PP2xDP4 base saturation c768 from `opt_r3` (71.0).
Floor sweep table (`D.hyb_floor`) is `results_v6_floor/operating_points.csv`, AgentX rows. Mechanism text = the coordinator's final wording.
Starvation check (AgentX PP2xDP4 C1024, `ppsched/results_v6/classes.txt`): declared-0 TTFT p99 96.6 s (v6) vs 92.7 s (base). The coordinator's "computed tok/s equals base within 0.7%" is
reproduced at equal C from the curves.csv files: C640 +0.34%, C1024 -0.65% (PP2xDP4), C640 -0.26%, C1024 -0.33% (PP4xDP2). The work-point values differ more (-1.6% / -1.0%) because the base saturation C differs (c768 vs c640); the page quotes the equal-C numbers.
FLOPs: `flops_extract.py` re-run on snap_v6 (PP2xDP4 c448 MegaMoE 75.2 PFLOP/1M, c640 and PP4xDP2 c576 70.9; the ideal-formula value is 70.8; the +6% at c448 is not explained).

TraceLab v3.1: every earlier v31 prefill number (ops, TTFT, ideal "observed peak") is replaced by the 6 h runs on `v31loop8.csv`, 3-6 h window:
`results_v31long_h` (ideal, PP8, base hybrids), `results_v31long_b` (DP8, TP8, CP1/2/4/8, owner g4/g8), `results_v31long_v6` (fl2048 PP2xDP4, fl4096 PP4xDP2; the no-floor rows are ignored).
Checked: all 20 v31 ops rows and 8 v31 hybrid rows equal the CSV `req_s_gpu` (0 mismatches). `half_drift_pct` is shown per point; |drift| > 25% = "非稳态" (1 s points: ideal -31.8, PP2xDP4 v6 -30.7, PP4xDP2 v6 -27.0, TP8 -29.1, CP -62 to -68, PP8 -18.3 steady).
TP8 saturation = max req/s among curve points with |drift| <= 25% = C128 0.258 (drift -5.4), which is the same C the selection rule's fallback picked; all TP8 points C192-C640 drift -27% to -48%, C768+ is collapsed (<= 0.15). CP1 has no point above C2048 yet (C>=3072 still running): "observed peak" C2048, drift -1.0, still rising (2.091).
The old v31 Analyzer rows (3 h, unlooped) were removed from data.json and the v31 button removed from the Analyzer charts (1b, 1b', 1c, 1d, 1e); v31 rows in D.eff are stubs (`noan`) so the req/s and TTFT views keep one entry per deployment. The TP8 indexer split lane (1e) lost its v31 rows for the same reason.
The v31 decode, scale and wide-EP attribution tables are untouched.

Cost table (overview, `t_cost`): $8/GPU-h; prefill $/1k req = 8/3600/rps*1000 from the v31 6 h work points (1 s: PP8 4.083 non-drifting; sat: PP2xDP4 v6 5.589);
decode = page decode_db7 usd x 2 (v31 owner g8 EP8 k8 c64 0.826 -> 1.652; v31 DP=EP EP64 k8 c2048 ESTIMATED 0.297 -> 0.595). OpenRouter bill per request = computed tokens x 0.80 + (197,483 - computed) x 0.05 + 601 x 3.10 per million, computed = tok/s / req/s of the chosen deployment.
Results per 1k req: 1 s 2.196 vs 13.45 (16.3%), sat 2.049 vs 13.64 (15.0%), sat + EP64 est 0.992 vs 13.64 (7.3%). These differ from the coordinator's 3 h numbers (prefill 0.86 / 0.41, decode 1.77 / 0.39); the page numbers are recomputed from the 6 h data and the page's own decode rows.

Labels: dp8 decode / scale layout shown as "DP attention（DP=EP）"; the wide-EP texts say "DP attention（DP=EP）EP64（DP=64）" (checked: `wt-m4-pricing/logs/20261204_scale/prepare.py` sets `dp_size = ep // tp`, tp = 1 for dp8).

Render (headless chromium, 1500 px): main 1280 px, no console errors, charts pf_bd / pf_cmp / ov_sc for both traces; kernel-bar totals vs `opt_v6/rungs.csv` R0: 87.3957 / 71.8447 / 94.4408 / 78.4964 (CSV 87.3956 / 71.8447 / 94.4407 / 78.4964).
Screenshots: `shots/v6_*.png`.

## Round w300 (TraceLab v3.1 on v31w300r10, 4 h, 2-4 h window)

Replaces every TraceLab prefill number of the previous round (ops, TTFT, hybrid rows, cost table). Trace `traces/v31w300r10.csv` (manifest beside it): v31 with every tool wait clipped at 300 s
(`v31_for_sim.py --max-tool-wait-ms 300000 --repeat 10 --seed 0`; 87,230 sessions, 9,941,100 rounds, 243,900 clipped waits); mean prompt = (prefix 1.943e12 + input 1.986e10) / rounds = 197,481, output 5.976e9 / rounds = 601 (page constants 197,483 / 601 confirmed).
Sources: ideal + PP8 `results_w300_hybrid`; DP8 / TP8 / CP1-8 / owner g4 / g8 `results_w300_base`; v6 hybrids `results_w300_v6` (pp2dp4_late_even_fl2048, pp4dp2_late_even_fl4096). `results_w300_v7` not used (not to be shown).
The base hybrids (no late binding) have no w300 rows, so the TraceLab hybrid bars are v6 only. The 非稳态 marks and the looped-trace text are removed (all points |half_drift| <= 6%); drift stays in tooltips and tables.
CP1, CP2, TP8 never reach busy >= 94%: their saturation point is the selection rule's "observed peak" (C1536 / C1536 / C512), stated in the figure caption and tooltip; TP8 no longer uses the |drift| rule.
Checks: all 20 v31 ops rows and 4 v31 hybrid rows equal the CSV `req_s_gpu` (0 mismatches). Cost table recomputed with the same method: 1 s PP2xDP4 v6 5.381 req/s -> prefill 0.413, +decode 1.652 = 2.064 vs OpenRouter 13.37 (15.4%); saturation 6.191 -> 0.359 + 1.652 = 2.010 vs 13.40 (15.0%); saturation + DP=EP EP64 c2048 ESTIMATED (decode 0.595) 0.954 vs 13.40 (7.1%).
Render: headless chromium 1500 px, main 1280 px, no console errors; shots `shots/w3_*.png`.

## Round dp8sched (DP8 + new scheduler)

Layout `pp1dp8_late_even_fl1024` (pipeline-head worker, pp_size 1, dp 8, scheduler v6, floor 8192/8 = 1024), shown as "DP8 + 新调度", no Analyzer (translucent bar, no breakdown), in D.hyb for both traces.
Sources: `results_dp8sched_v6_agentx` (1 s 2.005 c320-384, sat 3.088 c768) and `results_dp8sched_v6_v31w300` (1 s 5.215 c768-1024, sat 5.524 c1024), `operating_points.csv` / `curves.csv`; the `dp8` and `pp1dp8` rows there are controls and not plotted.
Comparison uses the page's existing DP8 (AgentX 2.520, TraceLab 2.888 / 3.785): TraceLab +80.6% / +45.9%, AgentX saturation +22.5%. The same-run AgentX dp8 control is 2.485 (+24.3%, quoted once next to it). The old-scheduler pp1dp8 control matches the page's DP8 at saturation within 1% (AgentX 2.515 vs 2.520, TraceLab 3.793 vs 3.785); at the TraceLab 1 s point it is 2.766 vs 2.888 (-4.2%), so the page only claims the saturation match.
Checked: the four D.hyb rows equal the CSV values; headless render shows the new bar in pf_cmp (both traces / points) and the marker in ov_sc, no console errors. Backup `snapshots/artifact_m4_study_pre_dp8sched.tgz`.

## Round w300fill (base hybrids + TraceLab Analyzer)

Base PP2xDP4 / PP4xDP2 on v31w300 (`results_w300_hybrid`): 1 s 4.083 / 4.981, sat 5.812 / 5.431; v6 vs base +32% / +6.5% (PP2xDP4), +4.8% / +5.8% (PP4xDP2). Shown as translucent bars (no Analyzer).
TraceLab Analyzer from `opt_w300/{rungs,kinds,locations}.csv` (34 runs, snap_w300), 26 runs used at the page's 1 s / saturation points (same selection rule as AgentX); flops_extract.py run on snap_w300. v3.1 buttons restored on pf_bd, pf_wf, f_eff, t_moe (+ pf_cmp r0, t_eff, heat, ov_sc). DP8 + new scheduler has a v3.1 breakdown; on AgentX it stays translucent.
Checks: pf_bd v31 bar totals equal opt_w300 R0 (sat: PP8 91.8, DP8 93.7, DP8+sched 78.6, PP2xDP4 v6 71.8, PP4xDP2 v6 77.7, ideal 71.2); headless render main 1280 px, errors []; shots `shots/fill_*.png`.
Not verified / gaps: dp8 c1536 MegaMoE FLOPs (R5 20.8 vs 15.8 ideal) are Analyzer-derived and unexplained; PP8/TP8/CP MegaMoE TFLOPS n/a (memory-bound necessary work). 1b' (pf_db8, t_db8: no db7 side on w300) and 1e (pf_idx: rows-vs-replicated lane) have no v3.1 button. Backup `snapshots/artifact_m4_study_pre_w300fill.tgz`.

## 2d 最优 decode (ideal64, branch minimax-m4)

Data: `build_decode_opt.py` reads `experiments/m4_decode/results/` and writes `dopt_*` keys into `data.json`.

| Text | Value | Source / check |
| --- | --- | --- |
| k8 plateau AgentX / v3.1 | 5,074 (c7168) / 5,193 | `curves.csv` out_tok_s_gpu |
| k0 max | 11,333 at c32768, user 22.1 | `curves.csv` |
| at user 100 / 200 (AgentX, scalar k8) | k0 7,883 vs k8 4,958; k8 4,560 vs k0 3,859 | log-linear interpolation of `curves.csv` (same rule as specdepth.py `at_user`) |
| breakdown shares | c16 MegaMoE 86%; c7168 step 98.3 ms: GEMM 28, MoE 27, draft 20, indexer 12, attn 10 | `breakdown.csv` |
| matrix rates / R4a÷obs | per cell | `bound_by_batch.csv` (`achieved`, `limit`, `r4a_over_obs`); limits = gpu/spec.json B200 sustained (copy 6,986 GB/s; bf16 1,440, fp8 2,778 TFLOPS). Cross-check: no displayed row's achieved exceeds its limit; leaves above the limit are flagged (GEMM 1.5–4.3% of its time) |
| compute-bound share | 13 / 27 / 62 / 60 / 60% at c128 / 1024 / 2048 / 4096 / 7168 | `bound_by_batch.csv` |
| spec depth best k, +13.8% at c7168, +61% @100, +102% @50 | `specdepth_curves.csv` + k0 rows of `curves.csv`, `specdepth.py` output `results/specdepth.txt` (k8 chain 4,909 @100) |
