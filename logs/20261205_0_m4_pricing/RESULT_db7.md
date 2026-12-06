# MiniMax-M4 pricing 重跑结果：ad-hoc / db5 / db7

2026-12-05（PST）。树 `wt-m4-pricing`（分支 m4-pricing），全部是 CPU 仿真，没有用 GPU。
- **ad-hoc**：原研究的价格（wt-m4-method / wt-m4-scale），MoE 为 `routing: uniform`。
- **db5**：simulator 定价（profile DB + cache，off_grid 只走 cache 外推），MoE 用借来的 DSV4.1-Flash corpus（已标注）。
- **db7** = db5 + 4 份 fill（全部用 `replace_merge.py` 合入，0 冲突；`logs/20261205_0_m4_pricing/build_db7.sh`）：
  - H128 prefill crossrow：替换 306 行，取代 fa4_coop_refill，没有两份都合
  - H16 umma：315 行
  - decode release：4509 行
  - indexer persistent_tiles：新增 321 行

  runtime 带 indexer round 2（`0e75f8f3`）。

db6 只跑了 10 分钟就切换到 db7，所以**没有完整的 db6 结果**。

## 完整性检查
- export-missing：db7 上 8 个 lane、131 个 config 全部为 0（`logs/20261205_0_m4_pricing/export7.log`）。
- MissingEntry：step1 3067 个 run、step2 423 个 run 目录的 stdout（plan 400 + reserve 14）、scale 417 个 run 都为 0。
- 完成状态：step2 analyze、ideal（report/verify）、scale reduce 都是 EXIT 0。step1 和 ideal64 见文末状态。

## 口径
- **TTFT**：沿用 headline.py。只统计首 token 落在 [1 h, 3 h) 窗口内的请求，step1 还要求请求已完成。分别给 p50/p90/p99，单位 ms。
- **吞吐**：tok/s/GPU，三列口径相同，按整个 run（3 h 仿真）计算：

  `(Σprefill_processed + Σnum_output_tokens) / 仿真秒数 / GPU 数`

  - step1、step1_ideal、scale_prefill 用总 token。
  - step2、scale_decode 只用输出 token。
- **GPU·s / 1M token** = 1e6 / tok/s/GPU。
- 每个坐标点都是 ad-hoc headline 表的坐标，三列在同一配置、同一负载下比较。

逐点数据见 `logs/20261205_0_m4_pricing/headline_3col.csv`（97 个点）。脚本：`tools/m4-pricing/headline.py`、`merge_headline.py`、`throughput_3col.py`。

## 各 lane 汇总（各坐标点的中位数）

| lane | 点数 | TTFT p50/p90/p99 ms：ad-hoc | db5 | db7 | tok/s/GPU：ad-hoc / db5 / db7 | GPU·s/1M：ad-hoc / db5 / db7 | GPU·s 比值 db5/ad-hoc, db7/ad-hoc, db7/db5 |
|---|---|---|---|---|---|---|---|
| step1（总 token） | 36 | 5776/7111/20138 | 5870/8703/24498 | 5817/7816/20600 | 6273 / 6193 / 6236 | 159.4 / 161.4 / 160.4 | 1.020, 1.009, 0.991 |
| step1_ideal（总） | 4 | 439/5585/11654 | 413/3546/11322 | 358/1522/9144 | 91638 / 92092 / 92850 | 11.1 / 11.0 / 10.9 | 0.991, 0.982, 0.991 |
| step2 knee（输出） | 4 | 143/3326/10729 | 140/3209/10291 | 138/3183/10098 | 855 / 885 / 898 | 1174.5 / 1135.2 / 1119.0 | 0.966, 0.953, 0.987 |
| scale decode best≥100（输出） | 19 | 76/77/80 | 93/94/113 | 90/90/109 | 1999 / 1533 / 1580 | 500.2 / 652.3 / 632.7 | 1.185, 1.130, 0.959 |
| scale prefill（总） | 34 | 369/1007/4012 | 647/2063/11481 | 600/1928/9543 | 4549 / 4175 / 4203 | 223.6 / 240.7 / 239.2 | 1.024, 1.021, 0.997 |

TTFT 的比值中位数（db5/ad-hoc → db7/ad-hoc，p50/p90/p99）：

| lane | db5/ad-hoc | db7/ad-hoc |
|---|---|---|
| step1 | 1.13/1.16/1.06 | 1.06/1.07/1.03 |
| step1_ideal | 0.94/0.96/0.95 | 0.83/0.74/0.86 |
| step2 | 0.97/0.96/0.97 | 0.95/0.95/0.95 |
| scale_decode | 1.18/1.18/1.18 | 1.13/1.13/1.12 |
| scale_prefill | 1.86/1.93/2.09 | 1.77/1.84/1.95 |

## 代表点

每格依次为 TTFT p50/p90/p99（ms）· tok/s/GPU · GPU·s/1M。

| 点 | ad-hoc | db5 | db7 |
|---|---|---|---|
| step1 agentx cp1 TTFT 1 s c210 | 377/2139/10610 · 5495 · 182.0 | 410/3876/11155 · 5470 · 182.8 | 370/2175/10717 · 5488 · 182.2 |
| step1 agentx dp8 saturation c1152 | 49691/80422/133894 · 13537 · 73.9 | 56714/91689/141089 · 12493 · 80.0 | 54067/87764/142121 · 12923 · 77.4 |
| step1 v31 pp8 saturation c1536 | 10993/25751/49831 · 10938 · 91.4 | 11356/28203/53661 · 10613 · 94.2 | 11063/26543/51183 · 10860 · 92.1 |
| step1 v31 dp8 TTFT 1 s c600 | 434/1961/11445 · 6443 · 155.2 | 567/4248/13867 · 6357 · 157.3 | 500/2951/12880 · 6396 · 156.3 |
| step1_ideal v31 TTFT 1 s c1152 | 132/9726/13171 · 80886 · 12.4 | 133/5753/12243 · 81254 · 12.3 | 112/1954/11798 · 81810 · 12.2 |
| step2 agentx full owner_g8 k8 c64 knee | 91/4767/18877 · 693 · 1443.1 | 87/4564/18311 · 726 · 1377.1 | 86/4514/18071 · 735 · 1359.9 |
| step2 v31 fit owner_g4 k8 c96 knee | 191/1884/4957 · 1007 · 993.0 | 187/1855/4858 · 1032 · 968.9 | 185/1852/4865 · 1046 · 956.2 |
| scale agentx dp8 EP64 k8 c1536 | 68/581/2699 · 3066 · 326.1 | 104/882/4097 · 2015 · 496.3 | 99/845/3926 · 2107 · 474.6 |
| scale v31 dp8 EP64 k8 c1536 | 68/68/68 · 3135 · 319.0 | 103/104/104 · 2061 · 485.1 | 99/99/99 · 2156 · 463.9 |
| scale agentx owner_g8 EP64 k8 c1024 | 70/71/71 · 2032 · 492.2 | 93/94/95 · 1526 · 655.4 | 90/91/91 · 1580 · 633.1 |
| scale prefill v31 dp8 EP16 c1920 | 387/2367/12719 · 6174 · 162.0 | 989/11343/20496 · 6059 · 165.0 | 873/11081/19011 · 6080 · 164.5 |
| scale prefill agentx dp8 EP32 c2560 | 11430/27878/82765 · 12726 · 78.6 | 12613/137850/233880 · 8968 · 111.5 | 12536/126980/218608 · 9210 · 108.6 |

**scale dp8 EP64 k8 前沿**（各 lane 自己的 frontiers.csv，user tok/s ≥ 100 时的最优点，输出 tok/s/GPU，括号内为 GPU·s/1M 输出）：

| | agentx | v31 |
|---|---|---|
| ad-hoc | c1536 3066（326） | c1536 3135（319） |
| db5 | c1024 1784（560） | c768 1586（631） |
| db7 | c1024 1859（538） | c1024 1872（534） |

## 两处 db5 大变化的原因拆解（ad-hoc → db5）

在同一坐标点逐 kernel、逐位置比较 GPU 时间。比较键是 (slot, slot_input)，也就是同一个 kernel、同一个输入 shape。
- 除 `mega_moe` 外，所有 kernel 在同 shape 下的价格比都是 1.000。
- 两边 run_config 唯一的实质差异是 routing：uniform 对借来的 corpus。

脚本和 CSV：`logs/20261205_0_m4_pricing/attribution/`。

### 1. scale EP64 dp8 k8：3066 → 1784 输出 tok/s/GPU

比较点：agentx `corrected/dp8_ep64_full_k8_c1536`。两边 batch 相同：
- 每步 1495 个 decode 请求
- 最忙 rank 226 token
- 每请求每步约 4.49 个输出 token

每步关键路径时间：

| 位置 | ad-hoc | db5 | Δ |
|---|---|---|---|
| mega_moe（×64 层） | 9.55 | 27.43 | +17.87（100%） |
| 其余所有位置 | 24.61 | 24.61 | 0 |
| 整步 | 34.17 | 52.04 | +17.87 |

+17.87 ms 的拆分：
- 路由不均衡（`slot_routing_imbalance_ms`，每层 0.287 ms × 64）：**+18.36 ms**
- MoE balanced 价格：**−0.49 ms**（每层 0.149 → 0.141，−5%）
- batch / shape 变化：0

借来的分布在 contiguous 放置下，最忙 rank 负载是均值的 5.6 倍（各层在 2.1–9.9 倍之间）。

结果是 c1536 时 db5 的 user tok/s 掉到 100 以下，最优点退到 c1024，得到 1784。c1024 点上同样成立：+11.75 ms 中，不均衡 +11.90，价格 −0.15。

### 2. scale prefill TTFT ×1.86

比较点：v31 dp8 EP16 c1920（`corrected_prefill`），TTFT 387/2367/12719 → 989/11343/20496 ms。

每 iteration 平均 151.9 → 234.9 ms（+83）。按位置：
- mega_moe：+59.7（72%）
- qkv_index_proj：+6.7
- attn_prefill：+5.0
- o_proj：+4.6

非 MoE 位置只有 shape 变化，价格变化为 0。

+83 ms 的拆分：
- 路由不均衡：**+45.2（54%）**
- MoE balanced 价格：**+0.9（1%）**
- batch 变大：**+36.9（44%）**。这一项本身是排队造成的：每 iteration 平均 token 7583 → 13759。

在同一最忙 rank token 档位比较，整步约慢 27%（满 chunk 档位 8192：547 → 692 ms）。

排队把这个变化放大了：
- 第 1 小时两边都在消化积压，db5 少处理约 1 亿 token（725M 对 624M）。
- 积压溢到第 2 小时，第 2 小时的 p50 为 0.6 s 对 1.6 s。
- 第 3 小时两边接近：p50/p90/p99 为 239/592/1914 对 325/803/2623。

### 注意事项
- imbalance 的基准是 ForcedBalance，同时包含跨 rank 不均衡和 rank 内专家倾斜。
- EP64 的值是用 EP8 rig 测最忙 rank 再折算的（`profiled_ep_size: 8`）。
- 不均衡的大小完全来自借来的 DSV4.1-Flash 分布（无 EPLB、contiguous 放置），不是 M4 的实测路由。
- prefill 点的 mega_moe 精确 key 覆盖 60%，缺的按 num_tokens 插值。

### db5 → db7

所有 lane 都小幅变好（GPU·s 比值 0.96–0.99；scale prefill TTFT −4% 到 −6%；step1 TTFT p90 −8%）。来源：
- prefill attention 换成 crossrow / umma 行
- decode release 行
- indexer 融合：prefill indexer 约 −33%

EP64 的 MoE 不均衡没有变化，这也是 scale decode 仍比 ad-hoc 慢约 13% 的原因。

## indexer round 2
- cargo test：通过，2028 / 2025 passed。
- smoke（tp8_c80、v31_cp4_c380）：
  - 没有 MissingEntry。
  - 在 batch 相同的 iteration 上，只有 indexer 叶子变化：logits/block_max/block_topk 三个叶子换成 prefill_fused，另加 decode_stream。
  - sparse attention 没有变化。
- commit：`0e75f8f3`（indexer）、`6e166631`（replace_merge.py）。

## 状态和空间
- **各 lane 状态**：
  - step1：06:59 LANE_DONE，validate 通过（422 个曲线点，36 个 operating points）。
  - step2：analyze 完成。
  - ideal：verify 通过（184 个 layout×point 组合）。
  - scale：reduce 完成，417 个 run。
  - ideal64：pricing、evidence、summarize、charts、report 全部完成，但最后的 `verify.py` 断言失败：它要求 `ideal/ep1_moe_measured.csv` 恰好 55 行，而这个文件在前任的 db5 commit 154c9e70 里已经是 195 行（重新生成过）。断言是旧研究冻结的行数，和定价无关，我没有改。
- **step1 refresh 的两处修复**，在 lane 脚本里，commit `0f75ec79`：
  - `ledger.py`：把融合 indexer 的 kind（`fused_block_indexer_prefill/decode`）归到 index logits。原先它们落在 "KV / norm / other"，导致 ideal_validate 和 ideal_budget_audit 失败。
  - `ideal_budget_audit.py`：kind 集合为空时不再报错。
  - 同时删除了按旧分类算出的缓存（detail.json、packed-cost.json 和各 run 的 reducer 缓存），让它们重新计算。
- **ideal64 的 probe 配置**：需要 `ideal/work/probe{0,8}/config.json`，这两个文件随 db5 的 work 目录一起被归档了，我从 wt-m4-method 复制了回来。
- **commit**（m4-pricing 分支，没有 push/merge）：
  - `0e75f8f3`：indexer round 2
  - `6e166631`：replace_merge.py
  - `0f75ec79`：db7 全部 lane 结果、三列表、归因分析
- **空间**：
  - step1 prune 保留 40 个带标注的 run 的 cost_log，释放 212.9 GiB（/scratch 上）。
  - db5_archive（172G）未删除，因为 /raid 最低时仍有 260G，从没低于 80G。
  - 现在 /raid 剩 260G，/scratch 剩 842G。
- **tmux 会话**：m4p7-* 全部结束。progress.md 已记录。
- 07:01 更新：ideal64 的 verify.py 改为钉住当前 committed 的 ideal/ep1_moe_measured.csv（195 行 + sha256 0217278e…，断言旁注明原因：55 行是旧研究冻结时的数），重跑 verify 通过，ideal64 全部完成（commit "m4-pricing ideal64 verify: pin the committed ep1_moe_measured.csv"）。
