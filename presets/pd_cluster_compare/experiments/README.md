# pd_cluster_compare experiments (GLM-5.3-Flash colocated vs PD, 2026-11-26 .. 2026-12-03)

Simulation presets and scripts of every experiment behind the Insights page "GLM-5.3-Flash 部署方案对比"
(artifact `VF8jLQhYiNGaRmmHfMb4SH`), one directory per experiment, named as its `logs/<name>/` directory.
Each holds the launched presets (`*.yaml`), the scripts that made them or read their results
(`make_presets.py`, `extract.sh`, `rows.py`, ...), and `REPORT.md` where one was written. Run outputs are not here
(`logs/` is git-ignored); the rows the page shows are in `artifacts/glm53_deploy_compare/results_*.jsonl`.

Run one from the repo root, for example:

```bash
uv run python -m launcher presets/pd_cluster_compare/experiments/20261203_28_agentx_rerun/*.yaml --no-analyze --parallelism 64
```

`log_dir` in each preset points at `logs/<name>/runs/...`. Traces are under `trace/pd_cluster/` (see the README
there; `make_all.sh` regenerates them, the AgentX study trace is also on HF `UW-SyFI/servingstudio-workload`
`traces/agentx_pd/`). Experiments before 2026-12-03 that name `agentx_long_c*`, `agentx_x16_c*` or
`agentx_full_c*` (other than c128/256/512) use per-load traces that are no longer kept; regenerate them with
`trace/agentx/agentx_to_sessions.py` (each experiment's `gen*.sh` or the trace's manifest gives the arguments).

## Current: the page's data

| experiment | what |
|---|---|
| `20261128_17_rerun` | Full rerun after the KV-budget fix: every deployment on TraceLab v3.1 (3.5 h, window 60-210 min) and AgentX, MegaMoE on, P:D sweeps with D fixed at 16 GPUs. **v3.1 rows of the page.** Its AgentX rows are superseded by 28. |
| `20261203_28_agentx_rerun` | All AgentX points of 17 rerun on the single trace `agentx_turn0_150k.csv` (3 h, window 60-180 min). **AgentX rows of the page.** |
| `20261201_25_dpp_panic` | DP-P AgentX mbt8192 c512 panic: root cause, fix, and the completed point. |
| `20261203_27_trace_steady`, `20261203_27a_trace_steady_early` | 6 h steady-state check: dedicated 16x-recycle per-load traces vs the single trace; 60-180 vs 180-360 min. |
| `20261202_26_agentx_single_trace` | First single-trace comparison (44k trees) and the 150k-tree generator (`gen150k.sh`). |
| `20261201_24_kda_tp_nccl` | KDA tensor-parallel communication priced with NCCL broadcast / reduce (page KDA section). |

## Simulator speed and launcher (timing benchmarks, same presets as 17)

`20261128_18_sim_speed`, `20261128_19_trace_cache`, `20261129_22_launcher_sched` (reports);
`20261129_20_bigsweep_bench`, `20261129_21_bigsweep_clean`, `20261129_23_bigsweep_final` (timing copies of 17);
`20261128_17_remote_test` (remote launch smoke);
`20261203_29_sim_mem` (per-run memory on agentx_turn0_150k + launcher memory gate: 20-min single-member copies via `make_presets.py <tag>`, `probe.sh` base-vs-new head-to-head, `rssmon.py` RSS sampler; report wt-pd-cluster/logs/20261203_29_sim_mem/REPORT.md).

## History (superseded; kept for the record)

PD vs colocated setup and fairness (2026-11-26):
`20261126_3_handoff_recheck`, `20261126_5_sat_compare`, `20261126_6_prefill_only`, `20261126_7_pd_vs_dp8`,
`20261126_8_tp_vs_dp_predict`, `20261126_9_landed_read_fix`, `20261126_10_pd_vs_dp8_laddertop`,
`20261126_11_colo_kvmatched`, `20261126_12_colo_fair`, `20261126_13_agentx_k2`, `20261126_14_pd_pending_cap`,
`20261126_15_full_trace`, `20261126_16_dp_imbalance_predict`, `20261126_17_wait60`, `20261126_18_unified_kernels`,
`20261126_21_unified_conc`, `20261126_25_colo_chunk`, `20261126_26_mix_delay`, `20261126_28_imb_predict`,
`20261126_29_dp4x2`.

DSA / KDA placement and kernels (2026-11-26 .. 27):
`20261126_27_kda_tp`, `20261126_30_dsa_schemes`, `20261126_31_nvls_probe`, `20261126_33_dsa_study`,
`20261126_34_kda_tp1`, `20261126_35_kda_schemes`, `20261126_36_kda_dense_reprofile`, `20261126_37_kda_cp8_measure`,
`20261126_38_kda_dense_rerun`, `20261126_39_kda_schemes_dense`, `20261126_40_kda_deepdive`,
`20261126_41_kda_state_scan`, `20261126_42_flashqla`, `20261127_01_moe_tokens_check`, `20261127_02_kda_ag_schemes`.

Colocated curves, context parallel, prefill delayer (2026-11-27):
`20261127_03_cp_layer`, `20261127_04_colo_curve`, `20261127_05_colo_r10`, `20261127_06_colo_dsacp`,
`20261127_07_cp_curve_layer`, `20261127_08_cp_curve_dsa`, `20261127_09_curve_fill`, `20261127_10_delayer`,
`20261127_11_delayer_diag`, `20261127_12_cp_delayer`, `20261127_13_prefill_cost`, `20261127_14_delayer_fix`,
`20261127_15_cp_prefill_cost`, `20261127_16_delayer_neutral`, `20261127_17_kv_limit`.

AgentX matrix, MegaMoE, P:D ratio before the KV fix (2026-11-28):
`20261128_00_merge_test`, `20261128_2_pd_agentx_k3`, `20261128_4_agentx_matrix`, `20261128_5_mega_matrix`,
`20261128_6_pd_dpp_mega`, `20261128_7_ax_pd_ratio`, `20261128_8_mega_ep1_flash`, `20261128_10_ax_ratio_megaoff`,
`20261128_11_ax_load_fill`, `20261128_12_pd_dp8d`, `20261128_13_v31_ratio`, `20261128_14_ax_dp8d_ratio`,
`20261128_15_ax_dp8d_ratio2`, `20261128_16_kvfix` (aborted; replaced by 17).
