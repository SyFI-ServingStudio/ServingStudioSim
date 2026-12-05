# MiniMax-M4 独立 prefill 交接

工作树为 `/raid/kanzhu/ServingStudio/wt-m4-method`，分支为 `m4-method`。Step 0 的语料与指标在相邻目录。Step 1 的入口为 [报告](FINAL.md)、[离线交互图](charts.html) 和 [复现说明](REPRODUCE.md)。硬件口径为 B200 内核计时、B300 显存预算，窗口为模拟第 1–3 小时。独立 P 每请求仅产生一个 token，TPOT p90 和每用户速度记 NA。

| 交付项 | 已核对的结果 |
| --- | --- |
| 完整语料 | Step 0 提交 `ec7e16f4`。AgentX 共 98,827 个请求，其中 30,404 个输入超过 256,000 token。显式跨流复用额外覆盖 196,522,880 个 token。TraceLab v3.1 共 994,110 个请求。 |
| 部署与预算 | 9 种物理布局、422 个主线坐标。固定预算和自适应对照共 2,584 个布局/预算/并发坐标、248 个操作点。主线以平均 TTFT 一秒计，PP8 在 AgentX 和 TraceLab 分别为 2.027、2.586 req/s/GPU；饱和分别为 2.569、4.472。固定预算下，AgentX 饱和最高为 PP8 16K 的 3.027；TraceLab 最高为 DP8 每 rank 2K 的 5.249。 |
| Owner 取证 | `abc83575` 和 `56e5afad` 修复每 owner 的 EP 网格与投影组合计行数。一个满步执行 65,536 个节点 token，MegaMoE 每 rank 8,192 行、每层 3.38525 ms，64 层累计 216.656 ms，gate 再加 2.872 ms。全满步含 gate 为 26.798 GPU·s/百万 token。逐步取证见 [原始表](owner_saturation_steps.csv.gz)。Step 2 已查 238 份日志中 1,343,156 步均在旧网格内；cx-scale 已查的 33 个 prefill 运行受影响。[外部影响](owner_external_impact.csv) |
| 理想计价 | `03047361` 的 19.153 GPU·s/1M 已被替换。完整 EP1 的 49,152 和 73,728 行在 B200 上分别实测 21.046 和 32.391 ms，65,536 行暂取内插 28.610 ms/层。本次用这一定价重跑已有 55 个并发，AgentX 饱和 MoE 含 gate 为 28.210 GPU·s/1M，3.240 req/s/GPU。超出最大实测行才使用以持续 FP8 2,526 或 BF16 1,403 TFLOP/s 为上限的边际算量计价。[逐点变更](IDEAL_CHANGELOG.md) |

本交接随 Step 1 的收尾提交发布，可用 `git log -1 -- logs/20261204_method/step1/HANDOFF.md` 查到该提交。Step 1 的既有模拟均已完成，回执在 `runs_verified/`，启动参数在 `presets_verified/`。[运行清单](run_manifest.csv)记录原始 SLO 日志和预设散列。按最新端点计算的参考表已通知合并任务。[cx-ideal 状态](../ideal/STATUS.md)

## 接手顺序

1. 查 `../ideal64/ep1_moe_large.csv` 的 `num_tokens=65536` 行。直接补测归 cx-ideal64，tmux 为 `m4ideal64-fill65`，日志为 `../ideal64/work/fill65.log`。该作业要等共享 GPU，可执行阶段上限 180 秒，排队完成时间取决于资源。当前发布的参考使用两侧实测插值。拿到完整直接测量后，在本目录执行下列命令，保留本次冻结的所有坐标并生成新的逐点差值。

   ```bash
   source ../../../../.env
   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
   py=runtime/.venv/bin/python
   "$py" ideal_ep1_inputs.py
   "$py" -c 'from ideal_ep1_inputs import external; assert 65536 in external()'
   bash reprice_ideal.sh interpolation_to_direct65536
   "$py" ideal_validate.py
   "$py" ideal_budget_audit.py
   "$py" results_manifest.py
   "$py" charts.py
   "$py" report.py
   "$py" notify_ideal_revision.py
   ```

2. cx-ideal 重新读取 `ideal_points.csv`，按 `price_class` 区分实测、区间插值和越界估算。当前 SHA-256 为 `4575a14801b8327dfa07c0286ff01fb4a894cf3fa6577f657123c583bed43c28`。已写入其 STATUS；合并图由该任务维护。
3. 如继续加密理想 SLO 交点，可执行 `runtime/.venv/bin/python ideal_refine.py`。本次更正复用了已完成的网格，AgentX 的一秒交点两端为 C320/512，TraceLab 为 C1024/1152。TraceLab 未产生同时通过忙碌率、半窗漂移和等待年龄判据的理想饱和点；C576 的 1.883 req/s/GPU 为稳定候选中的观测峰。

[预算选择与逐层等待](budget_points.csv) · [同并发下的相邻预算对照](budget_tradeoffs.csv) · [理想逐块反例](ideal_exceptions.csv) · [验证记录](CHECKS.md)
