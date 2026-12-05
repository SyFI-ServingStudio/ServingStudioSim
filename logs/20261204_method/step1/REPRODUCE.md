# CPU 复现与数据溯源

工作树为 ServingStudioSim 的 m4-method 分支。完整语料、生成器和输出校验值见 Step 0。B200 提供成本，显存采用 B300 的 288 GB/卡。所有部署结果均为单节点八卡 CPU 离散事件模拟。[负载定义](../step0/FINAL.md) · [回放 SHA-256](../step0/replay.sha256)

| 运行目录 | 源码及数据 |
| --- | --- |
| runtime | bf99a0d6、req-frontend ebe41ac6、研究适配及 owner EP 修复。基础 SQLite 文件逐 blob 对账。 |
| runtime_cp | 在同一基础上合并 a3265330、54d83658、be15009c。CP 正式交接 c3da6315 与 be15009c 的模拟器、计时表、预设内容一致。包含 276 个实测通信形状、修正的 packed-KV gather 和大形状融合投影。 |
| runtime_pp | PP 架构 fff9587d，正式计时 32985502；交接 f7256d2b 的模拟器、计时表、预设与之相同。本研究追加 672 MiB P2P、16K EP1/gate/压缩以及 32K 压缩。PP1 只在单阶段参考设备上省略阶段间传输的建表。 |
| runtime_wide | owner 投影组可处理 g 倍的每 rank 行数，EP 保留每 rank 预算。合并 062edb09 的宽形状逻辑、68e37042 的融合投影测量、本研究测得的 EP8、MNNVL 和压缩等端点。 |

[四个二进制与 Git 标识](lane-versions.json) · [基础数据库清单](db_blobs.json) · [公共模拟适配](runtime.patch) · [owner EP 修复](owner_grid.patch) · [owner 投影组修复](owner_projection_grid.patch) · [PP 单阶段修复](ideal_single_stage.patch)

在工作树根目录执行。首次初始化要求相邻的 wt-minimax-m4 保留 req-frontend 提交，并可访问 Step 0 生成器所列的原始 trace。已建立的工作树可从校验原始散列或 replay_manifest 开始。setup_lanes.sh 为新目录构造可执行文件，输入包含已提交的独立物理测量分片。

```bash
source ../.env
s=logs/20261204_method/step0
d=logs/20261204_method/step1
uv run --with pandas python "$s/prepare.py"
python3 "$s/extend.py"
sha256sum -c "$s/replay.sha256"
bash "$d/setup_lanes.sh"
cd "$d"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
py=runtime/.venv/bin/python
"$py" replay_manifest.py
"$py" shapes.py tp8 dp8 owner_g4 owner_g8
"$py" shapes.py cp8 cp4 cp2 cp1
"$py" shapes.py pp8
bash refresh.sh tp8 dp8 owner_g4 owner_g8 cp8 cp4 cp2 cp1 pp8
```

回放读取成功坐标清单并按 trace、并发和策略重建 YAML。已有成功回执的坐标幂等跳过。一个最长任务优先的滚动池维持最多 20 个模拟，共享启动锁还计入并发执行的其他本任务脚本。每次提交及实际启动前检查 free -g 的 free 列，超过 210 GB 才准入。窗口为模拟第 1–3 小时。[所有成功运行与来源](run_manifest.csv) · [预算和网格合同](budget_contracts.json) · [调度入口](wave.py)

* **计时数据库。** 实测分片位于 budget_profiles/measured*。合并报告保留 SHA-256、输入记录数和冲突。另建 wide_reference/analytic_db 和 ideal_reference/analytic_db，只在这些独立副本写入解析计价条目。输出区分已有测量、由测量插值、使用解析端点以及 L1 查出网格的外推。理想大批 MegaMoE 优先采用 cx-ideal64 的单 B200 测点；超出最大行数时，从最大实测值按 FP8 2526 TFLOP/s 增量上限计时，BF16 gate 为 1403 TFLOP/s。大型 GEMM 若已有直接数据，优先使用原生测量。[宽网格端点](wide_pricing.csv) · [理想设备端点](ideal_pricing.csv) · [实测 GEMM](ideal_gemm_shapes.csv) · [冷缓存 B200 EP1 测点](ideal_ep1_anchors.csv) · [计价更正](IDEAL_CHANGELOG.md)
* **队列验证。** TP8 的 TraceLab C3072、AgentX C1280 在旧代码中，分别有 43、22 个三小时前到达的请求滞留至六小时。修复按请求原到达时间，把已经落到 HBM 的 tier 读取也纳入逾期通道；对应复跑在三小时尚未完成的 3056、1903 个请求全部在六小时前完成。[修复前](fairness_before.csv) · [修复后](fairness_followup.csv)
* **理想参考。** 闭环在 PP1 的完整单卡目标模型上运行，采用 65,536 行预算、无限 HBM 和八倍时钟。ideal_packed.py 将各操作点已完成请求以同样的前缀和新行重装至同一上限，给出满批服务成本和同一请求集合的对照。[闭环曲线](ideal_curves.csv) · [满批操作点](ideal_points.csv)
* **逐步取证。** owner_saturation_steps.csv.gz 保存最终饱和窗口的每步执行行数和 MoE 时间。owner_final_audit.py 还可在本工作树中读取修复前和仅修复 EP 的历史 Parquet 以重建对照。历史压缩文件或 Parquet 经逐文件 SHA-256 核对后可位于主机 scratch；原研究目录保留链接。[窗口对账](owner_moe_reconciliation.csv) · [修复后二进制对应的运行](corrected_owner_runs.csv)

运行 refresh.sh 时，有历史文件就重新审计新旧版本，否则保留随研究交付的修复前取证，仅重算最终饱和窗口。浏览器断网测试用系统 Chromium 与 Playwright 执行 node check-chart.cjs。[验证记录](CHECKS.md)
