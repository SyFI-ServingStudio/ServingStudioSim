# 复现 GB300 NVL72 研究

工作树的基点为 `minimax-m4@a9a80d5e`。使用本分支的目标架构、owner 网格修正、B200 profile DB 和 Step 2 原始 trace。单节点的 kernel DB、trace、模拟器及 Step 1 prefill 构建的摘要见 [provenance.json](provenance.json)。执行环境为 cayenne 的 ServingStudio 工作区。

## GPU 证据

分支已含 97 个原代理/对照测点和 56 个最忙卡测点的 SQLite 文件，以及局部/跨卡路由的逐次消融值。重新测量时在共享八卡 FIFO 内使用指定的 m4moe 镜像，按当时的运行耗时和少量余量填写 `-t`。下列命令从工作树根目录执行。

```bash
source ../.env
d=logs/20261204_scale
uv run python "$d/gpu_work.py"
/raid/kanzhu/m4pool/run8.sh -t 420 bash "$d/gpu.sh"
uv run python "$d/gpu_audit.py"
/raid/kanzhu/m4pool/run8.sh -t 150 bash "$d/overlap.sh"
uv run python "$d/overlap_reduce.py"
uv run python "$d/curves.py"
uv run python "$d/busiest_work.py"
/raid/kanzhu/m4pool/run8.sh -t 200 bash "$d/busiest.sh"
uv run python "$d/busiest_curves.py"
```

## 复跑已发布的坐标

`run_manifest.csv` 记录每个结果的配置哈希、实际目标显存、输入文件和角色。压缩的配置包保留每个点的完整 YAML 语义，包括固定的接受率、运行时长、草稿预算修正以及 trace 重放次数。回放器将新结果写在 `replay/` 下。大体积原始 Parquet 独立存放在 `M4_SCALE_RAW_ROOT` 下。以下示例使用当前工作区的挂载路径。

```bash
source ../.env
d=logs/20261204_scale
export M4_SCALE_RAW_ROOT=/scratch/kanzhu/20261204_m4_nvl72_replay
bash "$d/build.sh"
uv run python "$d/capacity.py"
uv run python "$d/replay.py" --dry-run
uv run python "$d/replay.py" --role primary_decode --run owner_g8_ep16_full_k8_c192
```

去掉 `--run` 可回放某一角色的全部点。完整 P 侧使用 Step 1 的会话感知 worker，固定的预构建二进制摘要见 [prefill_binary.sha256](prefill_binary.sha256)。可将 `M4_SCALE_PREFILL_BIN` 指向该版本单独保存的可执行文件，文件名为 `simulator`，使全机资源计数能够识别。D 侧使用本树的 release 构建。估计曲线以进程内适配器注入，宽 EP 的拟合数据与共享实测 DB 独立。任一终端上的回放使用同一并发和内存准入锁。

## 从原始数据归约

`corrected/` 为正式的最忙卡曲线，`runs/` 为用旧 EP8 接收直方图的对照。两者在不同目录保留供给或草稿预算修正的后继版本。脚本从完成请求 Parquet 切窗计数，从迭代成本树保留每个投影组和每个 owner 分支。以下命令在原研究目录中更新表格和离线图。回放输出可直接传给 `reduce.reduce_one(run)` 逐点核对。

```bash
uv run python "$d/collect.py" --once
uv run python "$d/coverage.py" --once
uv run python "$d/grid_audit.py" --once
bash "$d/refresh.sh"
uv run python "$d/fit_export.py"
uv run python "$d/provenance.py"
```

`grid_audit.csv` 中每行直接对应原始 run 的 manifest 和 `slot_input`。已修正的 prefill 取自身网格范围核验为零越界的结果。`grid_8192_check.csv` 在实际运行的最大形状核对日志计时与八卡 B200 锚点。图表内嵌 Chart.js 及数据。浏览器断网交互测试使用 `check_charts.cjs`。
