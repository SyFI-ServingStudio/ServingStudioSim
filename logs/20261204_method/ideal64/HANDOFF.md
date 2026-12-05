# EP64 decode 理想参考交接

此目录是本次工作的唯一提交范围。可用 `git log -1 --format="%h %s" -- logs/20261204_method/ideal64/HANDOFF.md` 从仓库根目录定位检查点。报告中的 EP64 实际成本含 ESTIMATED MegaMoE。理想成本仅按单张 B200 的 EP1 测量计。EP1 定价进程使用 8eaab6c6 的数据库和本目录的单卡补充测点。源运行提供每次迭代的请求、KV 长度、验证宽度与输出分母。

## 当前结果

- 协调方要求的六个大 M 均已实测。[九个新 EP1 行](ep1_moe_large.csv)含每个专家的路由行数、profiler 时间戳和原始 runner 指纹。65,536 行的十次冷 L2 耗时中位数为 **27.895 ms**（24.411–32.215 ms）。首次测量的原始数据见 moe_measurements.csv，正式九个测点的十次重复见 moe_large_samples.csv。另完成 7 个 GEMM、3 个 MSA2 和 16 个 indexer 形状的单卡计时。
- 已完成 26 个真实端点和 4 个扩批点的全步归约。64 个速度与拐点组合中，32 个已有配对，24 个未达到门槛，8 个待归约。每用户 100 tok/s、owner g8、k8 下，AgentX 与 TraceLab 的同批理想分别为 0.2270 与 0.2169 GPU·ms/输出 token。约八千请求/步时，分别为 0.2023 与 0.1957，距各自 FLOP 下限 2.46 与 2.43 倍。
- **在途任务为零。** `m4ideal64-observe` 已停止派发，最后六个模拟全部完成并核对。`m4ideal64-prices`、`m4ideal64-reduce` 和 `m4ideal64-fill65` 均已退出。GPU 作业和最终归约的退出码均为 0。

## 数据与复现

- [报告](FINAL.md)、[离线图](charts.html)、[速度坐标](points.csv)、[扩批与 KV 容量](batch.csv)、[逐块差额](blocks.csv)、[八卡差距](gap_vs_8.csv)均对应同一份[上游快照](source_points.csv)。[源运行清单](sources.csv)逐文件列出绝对路径、mtime 和 SHA-256。
- `work/endpoints/<raw_family>/<trace>/<run>/` 保存压缩后的完整步序 `inputs.zst`、重放核对记录 `verified.json`、实际分块累计量 `usage.json`、单卡计价 `price{1,2,4}/`。本机保留可复用的输入与二进制，约 18 GiB。Git 保存脚本、原始计时、端点归约和图表。重放程序取自 wt-m4-scale 的 b0b1074e，上游交接版本为 18587f53。新测 MegaMoE runner 位于 wt-m4-pp，版本 f7256d2b。

## 接手顺序

以下命令从本目录运行。先设置 `export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` 和 `py=../step1/runtime_pp/.venv/bin/python`。

1. 刷新 cx-scale 坐标并优先补完速度表缺失的 7 个源端点。它们对应 points.csv 中 8 个“未归约”组合的 run_lo / run_hi。执行 `"$py" evidence.py` 后设置 `export IDEAL64_FROZEN=1`。执行 `tmux new-session -d -s m4ideal64-next "cd '$PWD' && OBS_WORKERS=6 '$py' observe.py --selected > work/next.log 2>&1"`。重放只读上游，沿用此处已核对的端点。结束后执行 `"$py" observe.py --verify-existing` 和 `PRICE_WORKERS=6 "$py" price_runs.py --once`。对剩余全部已发布的 EP64 批量，执行相同重放命令并去掉 `--selected`。每次更新上游快照后重新核对坐标。
2. 检查 `work/draft.log` 与 [bench_aux.py](bench_aux.py) 的 `draft()`。当前 deepinfer 镜像缺少 vLLM FA4，未产出草稿大批量测点。下次只补该内核，使用 wt-m4-pp 配置中登记的 vLLM 镜像执行 `IDEAL64_PROFILE_IMAGE=vibesim-profiler-vllm:7fa5e1bfdafe6111 /raid/kanzhu/m4pool/run1.sh -t 180 bash bench.sh bench_aux.py draft`。该命令尚未在本检查点验证。本轮草稿成本来自相同单卡后端及持续速率约束的外推。MSA2 测试使用 runner 的有界合成物理页池，逻辑 KV 容量另由完整请求长度推导。
3. 锚点或源表更新后，依次执行 `PRICE_WORKERS=6 "$py" price_runs.py --once`、`"$py" evidence.py`、`"$py" summarize.py --closed`、`"$py" charts.py`、`"$py" report.py`、`"$py" verify.py`。离线交互验证见 [check-chart.cjs](check-chart.cjs)。仅在所有目标状态都得到解释后发布完整报告。CUDA 图冷 L2 计时与旧 CUPTI 锚点的采集方法不同，跨测点的计算/HBM 下限交叉只能说明算术强度。当前最大测试批量不能确定端到端渐近值。
