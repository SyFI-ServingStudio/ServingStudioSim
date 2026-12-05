# M4 optimality 交接

按协调人的收尾指令，在三个已完成的 EP64 run 处停止。两份 release Analyzer 均已构建，method 的 simulator 也已就绪。当前无本任务的在途进程、模拟或 GPU 作业。分析队列 `m4-opt-ladder` 已关闭。工作树为 `wt-m4-method`，本次交接提交可用 `git log -1 --format=%H -- logs/20261204_method/optimality/HANDOFF.md` 定位。

## 已验证的三条 EP64 结果

均为 **ESTIMATED**、完整 AgentX、k8。下表采用 batch-unlocked，全程 cluster GPU·ms 除以全程实际输出 token 数。末列是同一次命令生成两个策略与 kernel-limits 报告的墙钟秒数。

| 布局 | R0 | R2 | R5 | config gap | kernel gap | power gap | imbalance | idle | 墙钟 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| owner g8 c1024 | 0.49205 | 0.46989 | 0.27023 | 0.10791 | 0.04717 | 0.00901 | 0.02152 | 0.00063 | 8.81 |
| owner g8 c1536 | 0.41464 | 0.39996 | 0.23684 | 0.08408 | 0.03774 | 0.00907 | 0.01434 | 0.00034 | 8.28 |
| DP c1536 | 0.32604 | 0.31675 | 0.17775 | 0.08171 | 0.03305 | 0.00736 | 0.00881 | 0.00047 | 10.95 |

完整七级、六项差值和两个策略见 [rungs.csv](rungs.csv)。每个 run 均已核对六项差值加 R5 等于 R0，全部位置按 kind 和块合计分别还原 R2 至 R5。已逐份核对源目录与快照中 optimality 报告及 payload 的 SHA-256。[逐 kind 数据](kinds.csv) · [输入路径与报告指纹](sources.csv)

- owner g8 c1024 最大的两项 kernel gap 为融合 index logits/select 0.01674 和 MSA2 attention 0.01133。c1536 的前两项为 MSA2 attention 0.01133 和分页 index logits 0.00812。DP c1536 也以这两项居首，分别为 0.01133 和 0.00836。单位同上。三个点的 config gap 均大于 kernel gap。固定 batch 时 R3=R2，三个点的 kernel gap 分别为 0.14482、0.11453、0.10737。
- 在这三个 unlocked 点，目标模型的 `single_gemm` 块均为 R3=R4a，其 power gap 分别为 0.00617、0.00617、0.00538。**MegaMoE 的零差值不可解读为功耗受限**。EP64 曲线桥只向 simulator 返回估计时间，FLOPs 与 bytes 为零，且原生目录缺少此配置的 grid peak。其时间原样传到 R5，分别为 0.11062、0.08872、0.09104。其他所有配置成功取得 grid peak。M4 缺少 model.work 标签，R6/R7 均缺失。
- 全程 cost log 每 71 次迭代记一行。三个完整 run 都超过 kernel-limits 的 1,024 行上限。阶梯和 gap 来自完整 run 的 optimality 聚合；另外从每个 run 均匀取 9 条原始记录，只用于 kernel-limits 分类，耗时 0.25–0.32 s。`kinds.csv` 的分类与有效 slot 数按 kind 统计，在拆成多个块时重复显示；9 行不能给出整个 run 的类别占比。
- 源数据在 `../wt-m4-scale/logs/20261204_scale/corrected/agentx/` 下。标准 JSON 已写入对应稳定 run 的 reports 和 payloads。快照、峰值 sidecar 和分类样本位于 `/scratch/kanzhu/m4_method_optimality_20261205/`。scale Analyzer SHA-256 为 `01eef94ba65c868da3fa52c2fb34dd7e29e2adc764d43324b83cccbd28756d61`，method 为 `f783ee0f8066e0e4505b91d4122c69ccc5f9dc12e683e6a5dd23c5785fa2a05b`。本次使用的源提交分别为 `b0b1074e`、`48a0ab61`。

## 接手顺序

1. 在 `wt-m4-method` 执行下列命令恢复已选 run。脚本跳过本机已有 timing.json 的三项，从各自工作树运行 Analyzer，最多并发 4 个，启动前要求 MemFree 超过 220 GiB。EP64 DP 在当前 at100.csv 只有达到门槛的 c1536（118.23 tok/s/user），还没有恰好 100 的交点；脚本在启动时重新读取修正版前沿。检查新的 c_fast/c_slow，并保留实跑端点和插值的区别。

   ```bash
   source ../.env
   export SERVINGSTUDIO_NO_GPU=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=3 TOKIO_WORKER_THREADS=4
   uv run python logs/20261204_method/optimality/analyze_runs.py
   uv run python logs/20261204_method/optimality/reduce.py
   ```

2. 核对 method 的峰值来源和覆盖。Step 2 的 g8 c64 是 88.9105 tok/s/user。g4 同速点由 c80、c64 插值，c64 权重 0.1899964。TraceLab g8 c72 位于 `step2/reserve_runs/v31`。DP8 fit 在理想表的全布局拐点取 c128（仅过门槛），另列 c16 作为 DP8 自身按成本 110% 规则选出的点。Step 1 取六个饱和端点，以及 PP8 c360/361、CP–TP g1 c209/210 两对 TTFT 夹点。按 `../ideal/selection.csv` 对**已归一化**的端点值插值。先逐 run 检查 meta.caveats 与 grid sidecar 的 error；method 下另有生产 run 使用的固定 runtime 与扩展网格。
3. 核对旧成本树。Step 1 将各端点的 `detail.json`、`sanity-block-v1.json` 与 R2 对齐，旧表取 60–180 分钟。Step 2 的 `reduce.py` 对同窗纯 decode 步取 Max 分支并按步平均，Analyzer 全程含混合步，对分支取均值再锚定 R1。先复现相同样本、相同分母的 balanced fold，再分别量化窗口、混合步与 Max/均值的差异。旧表的 ms/步不能直接与 GPU·ms/输出 token 相减。
4. 审计理想参考。65,536 行 EP1 MegaMoE 单次 72.15545 TFLOP，按 FP8 MMA 2,526 TFLOPS 得 28.56510 ms。早期 8K 锚点为 16.03454 ms（4.500 PFLOP/s）；已发布 ideal/FINAL.md 的 16K 锚点为 19.40780 ms（3.718 PFLOP/s）；上游新 49,152 锚点为 28.18763 ms（2.560 PFLOP/s）。64 个 MoE 层、完整 65,536 行批次若只对此项施加持续速率下限，每百万 token 分别增加 12.237、8.943、0.369 GPU·s。这是固定形状敏感性，尚未对全窗加权。依次查 `step1/early_ideal_prices.csv`、`step1/ideal_reference/spec_peak_prices.csv`、`step1/ideal_pricing.csv`。新定价正在替换上游结果，需按版本核对 `ideal_points.csv`、packed 目录及实际使用的其它 kind、decode 理想价。
5. 补全跨 run 排序、调度与布局解释、逐项 R2 对账，以及离线 Chart.js 和中文 FINAL.md。可复用 `../step2/chart.umd.js`、许可证及 `../ideal/check-chart.cjs` 的离线交互测试。交接时这些工作尚未完成。
