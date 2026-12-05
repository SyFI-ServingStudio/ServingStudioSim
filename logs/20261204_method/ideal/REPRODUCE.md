# 复现

在本目录执行命令。输入为同一 checkout 中 Step 1、Step 2 的冻结运行、预设、B200 实测 DB 和原始事件文件。运行脚本在本目录的 work 下构建独立二进制、保存重放和中间结果。[源表指纹](sources.csv) · [计时 DB 与模型配置指纹](decode_sources.csv)

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../step1/runtime_pp/.venv/bin/python
"$py" select_points.py
bash build_observer.sh
bash build_pricer.sh
"$py" observe.py
"$py" price_runs.py decode
"$py" combine.py
"$py" flops.py
"$py" provenance.py
"$py" chart.py
"$py" report.py
"$py" verify.py
```

首次复现使用空的 work 目录。build_pricer.sh 直接从提交 8eaab6c6 提取单卡计时 DB，已对实际调用的每种内核逐文件核对指纹。重放读取 Step 2 每个端点原始 run_config，保留负载和调度器，按原步序逐项比较事件、总时间和完成 token 数。observer.patch 在完整运行中记录内核时间、行和上下文，只改变诊断输出。pricing.patch 作用于理想单卡计时副本，真实布局的原始计时保持其来源版本。若替换了内核 DB、补丁或输入快照，请使用新 work 目录重新计算。observe.py 最多滚动运行 7 个 CPU 模拟，price_runs.py 最多 3 个，并在每次启动前检查 MemFree。

combine.py 读取 Step 1 的正式分解、独立理想操作点及其原始日志，核对 owner 网格、65,536 行预算与 EP1 最大测点。blocks.csv 中 real、ideal、delta、abs_gap 共享 unit，delta 为实际减理想。ideal_outside 是带有网格外推的 slot 时间。decode 的 ideal_estimated 另含网格内最近实测点换算。两种标记均可覆盖同一 slot 内未外推的调用。selection.csv 的 run_lo 和 run_hi 是相应步骤 runs_verified（prefill）或 runs（decode）下的真实目录；bars.csv 另给理想端点与权重。prefill 理想端点写为相对于 step1 的 ideal_reference/packed 路径，其同名闭环运行位于 runs_verified/ideal。decode 的理想端点是同名运行的合并请求重放。

浏览器验证通过 Playwright 和 Chromium 离线执行。NODE_PATH 可指向安装 playwright 的 node_modules，CHROMIUM_PATH 可指向已有的 Chromium 可执行文件。

```bash
node check-chart.cjs
```
