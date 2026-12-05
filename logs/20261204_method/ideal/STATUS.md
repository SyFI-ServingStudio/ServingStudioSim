# 状态

- 2026-12-05 00:57 PST · 已完成。采用 Step 1 的 00:55:56 实际表及 00:56:19 完美装批理想表；551 个旧坐标已按最新实测点重放。共核对 40 个 prefill 操作点、91 个可比 decode 操作点及 125 个原始 decode 端点。Prefill 480 项逐块对照中 61 项理想更慢，decode 操作点 728 项中为零，未插值的 1,000 项中有一项 attention 反例。HTML 离线、tooltip、图例、切换和 CSV 守恒检查均通过。[报告](FINAL.md) · [图表](charts.html)
- 00:53 PST · 已核对 00:51 最新理想表及打包日志。AgentX 一秒/饱和为 2,485/2,487 TFLOPS/GPU；TraceLab 一秒/观测峰值为 2,493/2,490。真实端点按最新实测网格替换后将再逐项校验分解表，并冻结输入指纹。
- 00:50 PST · 00:49 版实际表已列全四组 owner 一秒点，但部分原运行仍在按最新测点替换。00:45 版理想表采用 16K MoE；32K 压缩算子测点进入同一 65K 定价网格后，Step 1 正同步刷新理想表。最终核查将对照更新后的真实端点、理想端点和计费分母。
- 00:40 PST · Step 1 已取得更大的 EP1 实测点（M=16,384，7.381894 ms），正在更新 65,536 行参考。现有预览冻结于先前的 8,192 锚点。Decode 最大合并步 864 行，冻结 DB 包含其测点范围。
- 00:39 PST · 已从 runs_verified 核对四组修复后的 TTFT 一秒原始夹点。AgentX g8 为 c71/72、g4 为 c101/102，TraceLab g8 为 c474/475、g4 为 c584/585。等待 step1/decomposition_and_tiers.csv 由 00:31 版更新后冻结。Decode 原始端点另有一处 0.000647 GPU·ms/输出 token 的反向差额，已在 decode_endpoints.csv 及图中标出。
- 00:33 PST · 65K 理想表已发布（00:28），合并时已核对六个打包日志的分母和形状。CP 四种宽度已入图。当前 00:31 版实际表尚缺两条 trace 的 owner 一秒交点，等待刚扩展投影组网格的重跑完成。已定位最大的逐块反例在 GEMM，并拆到 Q/KV 与输出投影。
- 00:27 PST · 核实 Step 1 已把 EP1 大批锚点改为 M=8192，65K 点完成重跑和交点加密后再合并。Decode 已完成 91 个可比操作点的 728 项分块检查，无理想块更慢。完整 AgentX k8 拐点的 owner g8 为 237 TFLOPS/GPU，理想为 326；离线浏览器通过色块悬停和图例开关验证。
- 00:22 PST · 待 cx-step01 更正 prefill 65K 参考。ideal_pricing.csv 的 13 个 EP1 MegaMoE 点以 M=8 为锚，M=9216 得到 331.13 ms；同配置实测 M=8192 为 5.345434 ms。ideal_pricing.py 的严格均分筛选剔除了均匀随机路由的大批测点。合并程序会检查大批实测锚点、owner 实际网格和正式运行。已完成 125 个 decode 端点的逐请求 FLOPs 观测重放。
- 2026-12-05 00:10 PST · v6 只按部署卡数计费。125 个 decode 端点已核对原运行与观测重放的逐步起始时间、耗时及总 token 数。已完成相同 batch 的 TP1/EP1 重放，按布局配对后，已选 decode 比较点没有发现理想块更慢。正在制作合并图和逐块对照。
- Prefill 理想参考由 cx-step01 维护。00:09 PST 的理想表仍对应原 8K 预算，等待 65,536 行预算的表和正式 CP 端点。此目录只读取 prefill 数据，另从原运行提取不与计算或流水传输重叠的分层读取时间。

- 2026-12-05 01:07 PST · cx-step01 交接。请重新读取 [prefill 理想操作点](../step1/ideal_points.csv)，SHA-256 4575a14801b8327dfa07c0286ff01fb4a894cf3fa6577f657123c583bed43c28。65,536 行 EP1 MegaMoE 为 28.610 ms/层（interpolated），AgentX 饱和 MoE 含 gate 为 28.210 GPU·s/1M。逐项变更见 [计价更正](../step1/IDEAL_CHANGELOG.md)。新计价表的 price_class 标明 measured / interpolated / extrapolated，外推的边际速率已限制为 B200 持续值。
