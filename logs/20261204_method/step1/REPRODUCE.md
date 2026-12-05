# CPU 重现

工作树为 `wt-m4-method`，基础模拟器为 `bf99a0d6`，req-frontend 为 `ebe41ac6f960b7a4e20873a881bce0a6ce2b716f`。冻结的 [适配补丁](runtime.patch) 增加纯 target unified 入口、跨流源会话的前缀查询、已落地的逾期读取可见性及归队和逐块行数观测。基础布局使用的全部 SQLite 表与该基础提交逐 blob 一致。[数据库清单](db_blobs.json)

以下命令在 ServingStudioSim 工作树运行。生成器读取 Step 0 列出的本地原始哈希语料与依赖图，已有回放文件可先只校验散列。完整语料统计表和逐请求压缩 CSV 已随 Step 0 提交。

```bash
source ../.env
s=logs/20261204_method/step0
d=logs/20261204_method/step1
uv run --with pandas python "$s/prepare.py"
python3 "$s/extend.py"
sha256sum -c "$s/replay.sha256"
python3 "$d/bootstrap.py" runtime
bash "$d/build.sh"
```

初次创建独立运行目录时运行 bootstrap；已有目录直接使用其中已构建的模拟器。PP 使用本工作树可访问的组件 commit，CP 使用共同祖先之后的架构更改与语义合并的 SQLite 数据测量。每种布局的冻结依据见本文件末尾。所有输入的绝对路径在生成预设时按照本机工作目录解析。每个实际运行的 YAML 与 Parquet 位于 step1/presets_verified 和 step1/runs_verified/<campaign>/<trace>_<layout>_c<C>。终止原因、完成数量和逐次结果散列见 [清单](run_manifest.csv)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
cd "$d"
runtime/.venv/bin/python replay_manifest.py
runtime/.venv/bin/python summarize.py
runtime/.venv/bin/python alternatives.py
runtime/.venv/bin/python windows.py
runtime/.venv/bin/python coverage.py
runtime/.venv/bin/python fairness.py --reduce
runtime/.venv/bin/python shapes.py tp8 dp8 owner_g4 owner_g8
runtime/.venv/bin/python shapes.py cp8 cp4 cp2 cp1
runtime/.venv/bin/python shapes.py pp8
runtime/.venv/bin/python charts.py
runtime/.venv/bin/python report.py
```

重放器对成功点作幂等跳过。一个滚动执行器按已测或估算墙钟耗时由长到短提交，允许 20 个 CPU 模拟同时运行。启动锁另计本任务当前存活的模拟进程，提交及启动前均读取 free -g 的 free 列，阈值采用 210 GB，留出 10 GB 余量。其他任务的模拟器使用独立配额。全部报告单位使用十进制 GB 和 Gi/Ki 二进制 token 数。

**PP 组件**。架构及初始 EP1 成本 `fff9587d`，来自 `m4-pp`。4K 对照采用实际测量可用的 4,096 行 arch 和微批上限，保留 even 分批。PP 的语义验收使用一段已测 4K 的 3 小时完整 AgentX 回放，所有八段均产生日志、首 token 截止与八卡 GPU 秒分解闭合。

**CP 组件**。预先验收至 `a3265330`，共同祖先 `91742662`。使用 `cp_setup.py` 将组件架构更改与本研究的适配三方合并，数据库语义合并保留基础量测。布局为八个 CP 分片，组内投影宽度分别为 8、4、2、1。测量固定长度 collective 之前的功能性 fixture 不进入部署曲线。

**饥饿验证**。旧代码在 TraceLab C3072、AgentX C1280 上分别留下 43、22 个已进入三小时窗口、到六小时仍未完成的请求。最终适配按请求原到达时间，把已落地的 tier 读也纳入逾期 pass。同样负载重新选择三小时时未完成的 cohort，分别为 3,056、1,903 个，六小时均已全部完成。原始旧结果保存在 runs/，当前结果保存在 runs_verified/。[修复前队列](fairness_before.csv) · [修复后队列](fairness_followup.csv)
