# Owner 的 MoE 输入与投影组预算

在完整 AgentX、C1024、模拟第 1–3 小时的满步中，八个 owner 各处理 8192 行。MegaMoE 一次调用的输入为 8192 行/rank，账本累计 64 个 MoE 层，节点执行分母为 65536 行。GPU·s/百万 token 等于每层单卡微秒数 × 64 / 8192。[逐步输入、耗时和分母](owner_moe_steps.csv)

| g8 的量 | 原网格 | 修复 EP 网格 |
| --- | ---: | ---: |
| EP 计时网格最大行数/rank | 1024 | 8192 |
| 8192 行/rank，MegaMoE 每层 µs | 2097.28 | 3385.25 |
| 两小时内 MegaMoE 越界迭代数 | 12132 | 0 |
| 整窗 MegaMoE / gate，GPU·s/百万 token | 16.385 / 0.370 | 26.447 / 0.351 |

g4 把 EP 网格上限误设为 2048，修复前后两小时 MoE 含 gate 分别为 25.470 和 26.799 GPU·s/百万 token。实际 EP 参数来自投影合组前各 owner 的最大行数；两种布局的独立 MoE 子树在账本中均按 64 层累加。修复使建表采用相同的每 owner 单位。[窗口对账](owner_moe_reconciliation.csv) · [EP 网格修复](owner_grid.patch)

同一模型还需区分投影组总行数与每个 owner 的行数。g8 在节点满步时投影和相关通信接收 65536 行，原先组网格只到 8192 行。在 128 Ki 前缀、八个 owner 同时各处理 8192 行的离线案例中，修复 EP 后继续扩大投影组网格，独立集合通信从 81.6 增到 336.3 ms，MoE 保持 219.5 ms。宽网格使用单独合并的 B200 实测端点，剩余大形状按最大实测载荷的带宽或适用的计算峰值计价。[投影网格修复](owner_projection_grid.patch) · [解析端点清单](wide_pricing.csv)

Step 2 的 238 份 owner decode worker 日志中，1,343,156 个记录步的最大输入为 225 行/rank，击穿旧 EP 网格上限的步数为零。cx-scale 在 00:15 PST 前完成的 31 个 prefill 与 2 个 corrected_prefill 运行均有越界，共 12,629 个记录步；已查的 scale decode 全部在旧网格内。这一判断以实际记录的输入范围为依据。[逐运行影响](owner_external_impact.csv)

以当前选出的 AgentX owner g8 饱和运行 C512 为例，第 3959 步八个 owner 各处理 8192 行，节点共执行 65536 行。MegaMoE 每层 3.385250 ms，64 层共 216.656 ms，gate 共 2.872 ms；完整同步迭代 918.628 ms。两个小时共 8103 步，含 gate 的整窗 MoE 为 27.402 GPU·s/百万 token。某些步骤只填满部分 rank，窗均成本因而高于全满步的 26.798。[饱和点所有迭代](owner_saturation_steps.csv.gz)

就第二处建表问题而言，g 个 owner 的投影组总行数不超过 g 倍最大本地输入。对于 EP 最大输入处在旧上限内的 decode 记录，这一上界也处在原热路径的组预算内。此结论适用于已核查的运行和配置。
