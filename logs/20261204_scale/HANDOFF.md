# MiniMax-M4 NVL72 阶段交接

工作树为 `/raid/kanzhu/ServingStudio/wt-m4-scale`，分支为 `m4-scale`，基线为 `minimax-m4@a9a80d5e`。本次提交冻结阶段结果。技术结论、逐点数据和离线图分别见 [FINAL.md](FINAL.md)、[points.csv](points.csv) 和 [charts.html](charts.html)。

## 已完成和在途状态

已归约 207 个完整负载的宽 EP 解码坐标，其中标准网格 191/992，另有 16 个补点。192 个通过供给与草稿槽检查。207 点均有 rank 等待、核覆盖和 MoE 网格记录。长度匹配子集另有 9/672 点。收尾锁定时的 10 个仿真全部到达三小时并完成归约；本任务的 CPU 仿真、GPU 作业和 tmux 会话均已结束，在途为零。[逐 run 收尾清单](checkpoint_runs.csv) · [覆盖与剩余坐标](validation.json)

旧 owner 网格的 33 个 prefill 运行共有 12,629 个已记录步骤越界。27 个同坐标重跑的越界数均为零，尚余 6 个旧直方图对照。正式修正曲线的 prefill 表包含 34 个零越界点，12 组中有 3 组包围平均 TTFT 1 秒。本研究 408 个解码运行共检查 2,348,110 个已记录步，越界为零；其中 184 个运行另有全步峰值验证。另审计 Step 2 的 400 个基线运行，已记录步越界同为零。[网格审计](grid_audit.csv) · [已修配对](prefill_grid_changes.csv)

完整 AgentX、owner g8、DSpark k8 在 **100 输出 tok/s/user** 处得到以下非支配前沿插值。EP64 估计输出率为报告 1,589 的 1.42 倍。若取“至少 100”的最佳已观测负载，EP64 DP attention c1536 达到 3,065.7 输出 tok/s/GPU、118.2 tok/s/user。两种读法对应不同运行点。[等速交点及端点](at100.csv)

| 证据 | EP | 交点两侧并发 | 输出 tok/s/GPU | 含缓存输入的总 tok/s/GPU |
| --- | ---: | --- | ---: | ---: |
| Step 2 仿真 | 8 | 24–32 | 385.8 | 79,158 |
| ESTIMATED | 16 | 184–203 | 1,380.0 | 281,255 |
| ESTIMATED | 32 | 571–609 | 2,035.7 | 415,261 |
| ESTIMATED | 64 | 1,024–1,351 | 2,258.6 | 460,864 |

仅取修正前后都有结果的相同负载集合，owner g8 的等速输出分别由 1,387.4 降至 1,380.0（EP16）、2,051.2 降至 2,048.8（EP32）、2,307.1 降至 2,258.6（EP64）。公共集合与各自全部已完成负载的交点可能不同。[同负载对照](crossing_common_loads.csv)

- `eba6a146` 接入多组 TP8 和 k0。`83c7cbd2` 保存 B200 代理计时、NVLink 配对和容量。`fc8db97a` 保存最忙专家 rank 的 56 个直方图计时及草稿峰值检查。原 EP8 的 55 个计时行全部复测，绝对相对误差中位数 0.180%，最大 0.804%。16 个 EP8 三小时对照的六项指标与 Step 2 一致。[核对结果](gpu_audit.json) · [EP8 基线](baseline_check.json)
- `cb2a2303` 修复 owner 的每卡 MoE 网格预算，`ea4f4f53` 覆盖 EP16/32/64。`8f15a229` 加入运行、网格及逐 rank 审计，`b0b1074e` 降低已完成请求的主机内存占用。M4 目标回归测试 19 项通过、1 项忽略。EP16 c192 与 EP32 c1024 的请求事件、状态、成本及归约值通过内存释放开关对照。[内存对照](memory_check.csv)
- 本研究只模拟一个 GB300 NVL72 域，采用 B300 预设的显存和 NVLink5 每卡带宽。所有 EP16/32/64 结果均为 **ESTIMATED**。B200 八卡代理保持每卡 t 和 top-4，按真实宽度最忙卡的专家直方图实测；只修正融合核中实测暴露的 NVLink 字节增量。真实宽 EP 的多 peer 信令、拓扑拥塞、B300 核耗时仍未测量。成本为每 GPU·h 4 美元，逻辑总 token 含缓存输入。[测量方法](method.md) · [显存容量](capacity.csv)
- 原始 Parquet 在 `/scratch/kanzhu/20261204_m4_nvl72_raw`，工作树下各 run 的 `raw` 是指向该卷的链接。复现清单和配置包只含已纳入各结果表的运行。[运行清单](run_manifest.csv) · [回放说明](reproduce.md)

## 接手顺序

下一位在该工作树中执行以下初始化。暂停标记来自本次收尾。运行器按成功标记复用同一坐标。所有接手的 tmux 会话应从此 shell 启动，并在 `progress.md` 登记。

```bash
cd /raid/kanzhu/ServingStudio/wt-m4-scale
source ../.env
export d=logs/20261204_scale
export M4_SCALE_RAW_ROOT=/scratch/kanzhu/20261204_m4_nvl72_raw
export M4_SCALE_PREFILL_BIN="$M4_SCALE_RAW_ROOT/build/fixed_prefill/simulator"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c "$d/prefill_binary.sha256"
rm -f "$d"/{monitor,collect,coverage,grid,compare,refine,repair,gridrepair,refresh}.stop
start_scale() {
    tmux new-session -d -s "m4-scale-$1" -c "$PWD" \
        "env M4_SCALE_RAW_ROOT='$M4_SCALE_RAW_ROOT' M4_SCALE_PREFILL_BIN='$M4_SCALE_PREFILL_BIN' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u '$d/$2' ${3:-} >> '$d/resume-$1.log' 2>&1"
}
start_scale status status.py
start_scale admission admission_snapshot.py
start_scale pressure pressure.py
start_scale collect collect.py
```

1. **先补旧 prefill 网格错误的余点。** 执行 `start_scale pfix grid_repair.py`。用 `.venv/bin/python "$d/grid_audit.py" --once` 和 `.venv/bin/python "$d/prefill_export.py"` 核实每个重跑的越界数为零。精确的剩余坐标见 [validation.json](validation.json) 的 `old_prefill_repairs_outstanding`。正式 prefill 表仅采用最忙 rank 曲线且通过网格核对的点。
2. **补正式 decode 与 100 tok/s/user 的同负载对照。** 执行 `start_scale primary primary.py`、`start_scale repair repair.py` 和 `start_scale compare compare.py`。用 `start_scale refine refine_live.py` 加密已包围 100 的交点。优先检查 [标准网格缺项](validation.json) 和 [修正前后共有负载](crossing_common_loads.csv)。未形成两侧括点的系列保留原标记，不能把门槛以上的最大观测点写成等速交点。
3. **补 PD 所需的 prefill 区间，再补长度子集。** 执行 `start_scale prefill prefill.py --corrected`。在 [prefill_at1s.csv](prefill_at1s.csv) 检查平均 TTFT 是否包围 1 秒，已有括点且区间较宽时，用 `start_scale p1s prefill_refine.py`。长度匹配对照另用 `start_scale fit fit.py`。
4. **重做归约并冻结新批次。** 所有运行器共用滚动准入，上限 20 个仿真，须保持主机空闲内存超过 200 GB。采集完毕后按 [reproduce.md](reproduce.md) 更新 CSV 与图，执行 `.venv/bin/python "$d/verify.py"`、`.venv/bin/python "$d/replay.py" --freeze` 和 `.venv/bin/python "$d/replay.py" --dry-run`。完整覆盖后更新报告的交接标记。
