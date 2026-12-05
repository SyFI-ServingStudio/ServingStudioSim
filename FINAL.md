# MSA2 prefill on B200

在 2,048 行、131,072 token 前缀上，H16 的宿主配对中位数从 144.57 降至 **121.93 µs**。交接时的宿主记录为 143.86 µs。同一形状在固定 vLLM 镜像中从 141.97 降至 **119.67 µs**。以下主结果来自固定镜像 `vibesim-profiler-vllm:7985875755474f91` 内同卡、同输入的配对测量。H16 基线为 `e9c4aa9c` 的 Gluon，H128 基线为同一提交的 elected FA4。

## AgentX 和 TraceLab v3.1 的实际 prefill 形状

每行汇总一个部署、一个负载区间的前十个桶。延迟按桶的调用次数加权并在这十个桶内归一化。覆盖率采用 workload lane 公布的累计 prefill attention 时间份额。分桶来自两组工作负载。B200 延迟在这些形状上用合成 FP8 输入逐次测量。small 和 large 是主要运行区间，thrash 是工作负载报告中的附录压力场景。[负载分桶及来源](../wt-m4-workload/logs/20261204_workload/targets.md) · [恢复的精确 token 中位数](tools/msa2-attn/profile/h16-prefill/workload-targets.csv)

| 部署 | 负载 | 前十桶时间覆盖 | 交接版 µs | 当前版 µs | 降幅 | 实测更快的桶 |
| --- | --- | --- | --- | --- | --- | --- |
| TP8 | small | 95.0% | 501.08 | 410.59 | 18.06% | 10/10 |
| TP8 | large | 84.7% | 349.46 | 287.42 | 17.75% | 10/10 |
| TP8 | thrash | 99.2% | 518.45 | 426.63 | 17.71% | 10/10 |
| DP8 | small | 92.9% | 946.82 | 856.28 | 9.56% | 10/10 |
| DP8 | large | 83.8% | 746.65 | 674.57 | 9.65% | 10/10 |
| DP8 | thrash | 99.4% | 1,114.98 | 1,003.99 | 9.95% | 10/10 |

下表列出 small 和 large 中 prefill 时间份额最高的四个桶。上下文是从原始工作负载记录恢复的追加后 token 数。分桶报告将它四舍五入到 Ki。独立 gather 列是 16 种向量化读法中最快的实测中位数，每种都校验有效 token 和物理页。该微基准还写出校验值，因此只能用来比较寻址和访存成本。

| 部署 / 负载 | 行数 | 结束上下文 | 时间份额 | 实测交接 → 当前 µs | 独立 gather µs |
| --- | --- | --- | --- | --- | --- |
| TP8 / small | 8,093 | 96,240 | 27.5% | 543.90 → 440.71 | 301.57 |
| TP8 / small | 8,093 | 170,148 | 21.8% | 548.93 → 443.13 | 303.56 |
| TP8 / small | 8,093 | 48,936 | 19.7% | 532.58 → 438.99 | 300.47 |
| TP8 / small | 8,093 | 24,549 | 11.3% | 524.69 → 438.50 | 299.52 |
| TP8 / large | 6,365 | 92,668 | 20.8% | 430.65 → 349.75 | 238.49 |
| TP8 / large | 6,311 | 47,683 | 17.2% | 419.28 → 345.45 | 235.55 |
| TP8 / large | 6,455 | 169,560 | 13.1% | 438.91 → 355.78 | 243.47 |
| TP8 / large | 6,320 | 24,337 | 11.9% | 415.24 → 345.30 | 235.06 |
| DP8 / small | 8,192 | 90,112 | 24.3% | 1,122.12 → 1,030.69 | 381.24 |
| DP8 / small | 8,192 | 172,032 | 21.6% | 1,153.73 → 1,038.22 | 383.79 |
| DP8 / small | 8,192 | 48,000 | 17.3% | 1,115.63 → 1,019.61 | 382.98 |
| DP8 / small | 8,192 | 24,576 | 11.1% | 1,112.54 → 1,013.04 | 378.84 |
| DP8 / large | 7,373 | 92,110 | 16.8% | 1,011.36 → 927.64 | 345.63 |
| DP8 / large | 7,364 | 47,448 | 15.7% | 1,005.98 → 918.19 | 345.43 |
| DP8 / large | 7,553 | 23,955 | 11.9% | 1,035.81 → 952.24 | 353.85 |
| DP8 / large | 7,229 | 167,540 | 9.4% | 1,000.06 → 914.81 | 340.54 |

逐桶窗口、逐头误差、原始字节数和计算吞吐参考见 [TP8](tools/msa2-attn/profile/h16-prefill/tp8-workload.csv)、[DP8](tools/msa2-attn/profile/h16-prefill/dp8-workload.csv) 和 [60 点独立 gather](tools/msa2-attn/profile/h16-prefill/workload-floors.csv)。[逐桶耗时与下界之比](tools/msa2-attn/profile/h16-prefill/workload-floor-comparison.csv) 同时给出实测耗时相当于连续访存下界和独立 gather 耗时的百分比。每次 CUPTI 计时之前至少置换 256 MiB，置换在计时区间外。每种实现在相同输入上运行，三个随机交错窗口取中位数，headline 使用五个窗口。

## H16 的归因

每个头独立维护 softmax 的参考最大值。FP32 分母先在线程寄存器内累加，直到尾部才跨线程归约。softmax warp group 提前判断旧 PV 累加器是否需要缩放，并在分母跨线程归约前发布 P。MMA warp 先发射下一 tile 的 QK，再消费上一 tile 的 P。Q 用 TMA 异步拷入，PV 完成和 K 槽释放共用一个 barrier，TMEM 使用 16x64b 读分值，各头只计算一次分母倒数。

交接时的宿主记录为页 TMA 梯级累计约 75 µs，QK 增量 9.6 µs，掩码至 FP8 P 增量 50.2 µs，环形同步增量 22.3 µs，PV 增量 8.4 µs，尾部增量 3.3 µs。75 µs 已包含前面梯级。[交接账本](tools/msa2-attn/profile/LEDGER.md)

最终的 H16 softmax warp group 一次读取该行的选择列表，生成每个 tile 是否含有填充或部分因果页的位图。完全可见的 tile 可跳过逐 token 掩码加载和选择。任何未来页、部分可见页或填充都会保留原有因果检查。最高权重桶的独立对照为 457.10 → 439.56 µs。[三十个桶对照](tools/msa2-attn/profile/h16-prefill/tile-mask-comparison.csv)

表中是同一次镜像构建的相邻消融差值，单位 µs。表末行为完整内核的总耗时。其前的代码生成差额记录从带运行时控制的诊断核到产线核的实测变化。所有有符号项之和等于总耗时。

| 阶段 | 2,048 交接 | 2,048 当前 | 8,093 / 96,240 交接 | 8,093 / 96,240 当前 |
| --- | --- | --- | --- | --- |
| 单 CTA 空内核 | 1.52 | 1.52 | 1.53 | 1.53 |
| 增加至每行一 CTA | 0.74 | 0.74 | 4.88 | 4.87 |
| warp 和环形缓冲同步 | 22.38 | 20.14 | 83.84 | 75.36 |
| 读取并映射逻辑页 | 5.25 | 4.15 | 18.99 | 14.29 |
| 页 TMA | 45.67 | 45.77 | 159.26 | 163.55 |
| FP8 QK | 8.86 | 8.76 | 30.96 | 28.20 |
| 掩码、最大值、exp、分母、FP8 P | 46.52 | 22.07 | 182.20 | 91.61 |
| PV 与流水等待 | 8.35 | 14.14 | 49.88 | 49.35 |
| 归一化、保护分支与 BF16 写回 | 3.66 | 2.94 | 16.43 | 12.91 |
| 诊断核到产线核的差额 | -1.09 | -0.72 | -3.69 | -2.09 |
| 完整产线核总计 | 141.87 | 119.52 | 544.28 | 439.58 |

QK 完成到 FP8 P 就绪之间的暴露时间，在 headline 从 46.52 降至 22.07 µs，在 small 首桶从 182.20 降至 91.61 µs。同期 headline 的环形同步增量从 22.38 降至 20.14 µs。

在 8,093 / 96,240 桶，加入 PV 后的增量从 49.88 变为 49.35 µs。这个差值包含 PV 等待 P 和阶段复用的时间。提前发布 P 改变了前后阶段重叠，因此不能直接从该差值推算 PV 的独立吞吐。

独立 gather 在 headline 上为 80.74 µs，完整内核高出 38.93 µs。small 首桶的独立 gather 为 301.57 µs，完整内核高出 139.15 µs。该桶的最低读取量为 62,018,788 B，输出为 49,723,392 B。按实测连续带宽换算为 14.51 µs。共享页的重复、随机读取与每行独立选页使这两个基准的计时差别很大。

独立的分段 softmax 梯表和全部计时窗口见 [stage-ladders.csv](tools/msa2-attn/profile/h16-prefill/stage-ladders.csv)。八个 softmax warp 在交接 headline 上耗时 244.53 µs。拆分 QK/PV 发射角色的候选为 148.87–228.21 µs。半精度或多项式 exp、把掩码搬到装载 warp 的方案也未胜出。各候选的运行阶段记录在 [candidate-ladders.csv](tools/msa2-attn/profile/h16-prefill/candidate-ladders.csv)。[Proton](tools/msa2-attn/profile/h16-prefill/proton-role-summary.csv) 使用 4 个 CTA 记录单 warp 区间。[NCU](tools/msa2-attn/profile/h16-prefill/ncu-headline.csv) 使用完整宿主 headline。在 4 个 CTA 的独立 Proton 复测中，MMA warp 等待 P 的区间中位数从 0.697 µs 降至 0.303 µs。各 warp 的区间互相重叠。

## H16 的十二个历史前缀点

单元格为镜像内交接版 → 当前版，括号为独立 gather，单位 µs。相同数值用作结束上下文时的另外十二点也已测量。[镜像原始窗口](tools/msa2-attn/profile/h16-prefill/image-continuity.csv) · [宿主复测](tools/msa2-attn/profile/h16-prefill/host-continuity.csv)

| 追加行数 | 64 Ki 前缀 | 128 Ki 前缀 | 256 Ki 前缀 | 448 Ki 前缀 |
| --- | --- | --- | --- | --- |
| 512 | 42.7 → 37.3 (23.5) | 43.9 → 37.9 (24.3) | 44.4 → 39.4 (25.9) | 44.8 → 41.3 (28.3) |
| 2,048 | 140.0 → 118.7 (80.0) | 142.0 → 119.7 (80.7) | 143.3 → 123.9 (82.4) | 145.0 → 132.5 (88.8) |
| 8,192 | 544.8 → 446.1 (304.6) | 553.5 → 448.0 (306.6) | 555.5 → 464.1 (312.0) | 556.6 → 500.4 (353.6) |

S1–S4 属于每请求九行的 verify 路径。保留 decode lane 交接时的连续性记录，在 128 Ki 上分别为 S1（16 个请求，H16）17.09 µs、S2（4 个请求，H128）21.55 µs、S3（128 个请求，H16）103–104 µs、S4（128 个请求，H128）229.79 µs。[原始归属与比较后端](../wt-m4-attn-decode/HANDOFF.md)。本次所有数据库替换只涉及 prefill 的 `rows_per_request=0`。

## 数值边界

实际负载的六十个桶逐行、逐头对照独立 PyTorch FP32，最大相对 L2 为 H16 3.60%、H128 4.07%，阈值均为 6%。另测了七种上下文、内部空槽、乱序页表、部分因果页、不同请求、多次最大值变化，以及逐位相同的空行和单 token 输出。

针对人为构造的最大 E4M3 输入，Q 与 K 的前 64 维分别置为 ±448 和 +448，后 192 维保留随机值。这会在所有分值上增加同一巨大常数。宿主 PyTorch 2.10 / CUDA 12.8 与固定镜像 PyTorch 2.14 / CUDA 13.0 选择不同的 cuBLAS SGEMM。在同卡、同字节的 H16 正偏移样本上，两种默认 FP32 参考相差 15.28%。H16 的独立 FP32 压力参考在乘 Q 前从每个有效 K 中减去同一有效向量，softmax 对这一公共分值偏移不变。该参考在 CPU 上与 GPU 中心化 FP64 的逐头差异最多为 0.0021%。最终 H16 对中心化 FP64 的误差为 0.002%，对镜像默认 cuBLAS 为 4.19%，两者均低于原有 6% 阈值。对宿主默认、未经中心化的 cuBLAS 为 14.48%，超出阈值。早期有序 FP32 实现复现了宿主误差。在相同的极值样本上，H128 冻结版继续满足其指定有序 FP32 参考，也通过默认 cuBLAS 检查，最大误差 2.14%。常规负载一律使用原有 FP32 矩阵乘法参考。[固定镜像逐项校验](tools/msa2-attn/profile/h16-prefill/image-oracle.log) · [宿主校验](tools/msa2-attn/profile/h16-prefill/h16-host-oracle.log) · [CPU 参考对照](tools/msa2-attn/profile/h16-prefill/centered-fp32-oracle.log) · [原始参考顺序差异](tools/msa2-attn/profile/h16-prefill/extreme-offset-diagnostics.csv) · [异常路径配对结果](tools/msa2-attn/profile/h16-prefill/extreme-score-comparison.csv)

H16 用 448 乘以每头 Q 的 L1 范数给原始点积求上界。超过 2¹⁷ 时才检查实际选中物理页的 E4M3 最大绝对值。若收紧后的上界仍超过 2¹⁷，同一 CTA 以 FP64 累积点积并在减去最大值后转回 FP32，随后用 FP32 计算概率及值加权和。合成负载的 175,259 行中有 0 行触发保护。真实模型的 Q 分布可能不同。[逐桶触发数](tools/msa2-attn/profile/h16-prefill/fallback-rows.csv)

在 R512、结束上下文 65,536 的专门压力测试中，0 个极端行时为 38.47 µs，1 个极端行时为 2,350.86 µs，2 个极端行时为 2,354.65 µs。[压力测试窗口](tools/msa2-attn/profile/h16-prefill/fallback-cost.csv)

## H128 注册、模拟器与 B300 交接

H16 产线源码提交为 `2da3ef2b`，315 行 B200 数据提交为 `68f8e936`。其余五个对照网格的最终数据提交为 `a81229e8`。独立校验 H128 当前冻结版 `msa2_fa4_final_anchor_panel8` 的 READY（SHA256 `4ae1912a0f348009715a611479c5dd5ed5d0d50c85e0d7ee9d8fb71d158c7ef9`）、SHA256SUMS（`176047619f525170dab46cd67f5afa1db59b407926262168731360ea9f82d92c`）及全部 33 个载荷。[校验清单](tools/msa2-attn/fa4_files.sha256) · [H128 冻结说明](profiling/runners/attention/sparse_shared_kv_fa4/README.md)

H128 注册按三个冻结版本依次完成。early-Q 的源码和数据分别为 `b23c007d` / `7cf81007`，warp-exp replay 为 `9964e792` / `c44bbafe`，final-anchor panel8 为 `5082c403` / `a6ebe5b1`。每次都独立验证并替换 306 行。

H16 两份产线文件的 SHA256 分别为 [Gluon 流水线](profiling/runners/attention/sparse_shared_kv_pipeline.py) `0710626024bc45acb99d9d15b8412f0de17d7e4aae12da0bcd7377233db6f75b` 和 [异常行重算](profiling/runners/attention/sparse_shared_kv_precision.py) `4fb6ceebfd59356c16c80438421e2f0871d3da32787978f7c859a5572b98c983`。

中间版本 warp-exp replay 的 27 个文件也经过相同检查，独立证据提交为 `bbcbd95a`。最终版本在大偏移时并行计算八个相邻 token 的点积，按最终参考分值判断是否重算。[中间版本的独立 30 桶比较](tools/msa2-attn/profile/h16-prefill/h128-warp-exp-replay-workload.csv)。[三个冻结版本的历史](STATUS.md)

H128 发射 Q 的同时读取元数据，交替的 softmax warp group 使用 shuffle 辅助 exp2，并跳过末尾全部为无效页的 tile。超大分值触发 CTA 内重算。冻结方在 2,048 行、结束上下文 133,120 的同步、QK、P、PV、完整内核五个阶段分别累计 125.56、182.15、235.14、243.97、267.24 µs。small 首桶的对应值为 476.83、699.50、903.55、948.74、1,041.62 µs。[H128 headline 梯表](tools/msa2-attn/profile/fa4-final-anchor-panel8/ledger.csv) · [首桶梯表](tools/msa2-attn/profile/fa4-final-anchor-panel8/top-ledger.csv)

| B200 prefill 后端 | H16 行 | H128 行 | 异常点 |
| --- | --- | --- | --- |
| triton | 315 | 306 | 0 |
| trtllm_selected_pages | 315 | 306 | 0 |
| sm100_paged_umma | 315 | 306 | 0 |
| fa4_paged_prefill | 0 | 306 | 0 |

逐个与 Rust 生成的配置坐标核对后，七个 B200 prefill 网格全部齐全。666 条 decode/verify 的所有测量字段与交接提交逐行相符。[注册审计](tools/msa2-attn/profile/h16-prefill/registry-audit.csv) · [28 份 profiler 测量记录](tools/msa2-attn/profile/h16-prefill/profile-fill-receipts.csv)。每次替换先填完整独立网格，再用 `launcher kernel-profile merge-db` 合并，逐行校验其余数据并检查 SQLite 完整性。Triton、TRT-LLM 以及 H128 native 共 1,548 条旧 prefill 数据也已按 256 MiB 置换重测。原通用 profiler 的默认值为 253 MiB。最终表有 2,835 条，包括原有的 666 条 Triton decode/verify。文件 SHA256 为 `c85af6175c5312e3c10c3349d12ca05cb6b2efdd3f9cb9da975f0c5e87da5097`。在六十个 workload 中位数上查询 Rust cache，共 210 个适用的后端和形状组合，全部具有精确或插值覆盖。[模拟器逐点前后值及其赢家](tools/msa2-attn/profile/h16-prefill/sim-workload.csv)

架构侧使用 `Op<SparseSharedKvMqaAttentionKernel>`。固定几何、数据类型和每请求行数由 `SparseSharedKvMqaAttentionKernelConfig` 指定，`SparseSharedKvMqaAttentionKernelInput` 接收运行时的行数和上下文长度。[Rust 类型和网格](simulator/src/timing/kernels/sparse_shared_kv_mqa_attention.rs)

Rust 对比所有已注册后端后得到下表。每组采用与直接测量相同的前十桶调用次数权重。

| 部署 / 负载 | 交接 DB 预测 µs | 当前 DB 预测 µs | 预测降幅 |
| --- | --- | --- | --- |
| TP8 / small | 488.00 | 409.12 | 16.16% |
| TP8 / large | 340.27 | 286.41 | 15.83% |
| TP8 / thrash | 505.28 | 423.58 | 16.17% |
| DP8 / small | 1,002.21 | 948.04 | 5.40% |
| DP8 / large | 784.17 | 740.70 | 5.54% |
| DP8 / thrash | 1,171.11 | 1,108.18 | 5.37% |

TP8 当前后端在三十个桶上的最大模拟器相对实测偏差为 3.51%。

DP8 当前后端在三十个桶上的最大模拟器相对实测偏差为 13.16%。

B300 的四份 prefill 网格依次为 Triton 621、TRT-LLM 621、native 621、FA4 306，另外准备了 210 个 workload 对照点。所有工作文件均在 CPU 上生成。SM100a 与 SM103a 均完成编译。本次硬件运行仅使用 B200。下列命令先在有模拟器的 CPU 工作树生成网格。最后一行是供 B300 owner 在 vLLM 镜像内运行的 FA4 测量命令。[工作文件路径及哈希](tools/msa2-attn/profile/h16-prefill/b300-work.csv)

```bash
uv run python tools/msa2-attn/cache_probe.py --workload-targets tools/msa2-attn/profile/h16-prefill/workload-targets.csv --include-fa4 --gpu 'NVIDIA B300' --work tmp/b300-prefill-workload-holdouts.json
for backend in triton trtllm_selected_pages sm100_paged_umma; do
  uv run python tools/msa2-attn/work.py "tmp/b300-prefill-${backend}.json" --sim target/debug/simulator --group 0 --backend "$backend"
done
uv run python tools/msa2-attn/work.py tmp/fa4-b300.json --sim target/debug/simulator --group 0 --heads 128 --backend fa4_paged_prefill
VIBESIM_PROFILE_RUNTIME=in-image python -m profiling fill --work tmp/fa4-b300.json --db tmp/fa4-b300-db --output-dir tmp/fa4-b300-fill
```

以下复测命令在共享池分配的 B200 上、上述固定 vLLM 镜像内运行。将工作树加入 PYTHONPATH，脚本会在每次计时前置换缓存。

```bash
git show e9c4aa9c:profiling/runners/attention/sparse_shared_kv_pipeline.py > tmp/handoff-prefill.py
python tools/msa2-attn/check_prefill.py sm100_paged_umma --require-native-extreme
python tools/msa2-attn/compare_workload.py tp8 tmp/handoff-prefill.py tools/msa2-attn/profile/h16-prefill/workload-targets.csv tmp/retest-tp8.csv
python tools/msa2-attn/ablate_prefill.py --controls --rows 8093 --prefix 88147
python tools/msa2-attn/ablate_prefill.py --soft-parts --rows 2048 --prefix 131072
```

将 prefill 分支并入带新 decode 行的分支时，使用 canonical merge-db，保留两侧新增行并排除已经换版的旧 prefill 矩形。继续优化 H16 时，可先看 8,093 行场景中从 P 到完整 PV 的增量以及仍暴露的 warp 同步。这两个量均可用当前产线源码的消融和 Proton 复测。

CPU 回归通过 6,341 项，38 项跳过。Rust 单元测试通过 684 项，4 项忽略。
