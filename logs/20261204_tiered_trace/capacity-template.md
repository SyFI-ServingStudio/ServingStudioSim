# MiniMax-M4 分层前缀缓存的吞吐与首 token 延迟

{headline}

[交互式吞吐与 TTFT 前沿](logs/20261204_tiered_trace/frontier.html) · [384 个容量与负载组合](logs/20261204_tiered_trace/cells.csv) · [各档最优配置](logs/20261204_tiered_trace/best.csv) · [全部已跑点，含 DP8](logs/20261204_tiered_trace/metrics.csv)

## 各负载的最高输出吞吐

选择通过过载检查且请求能装入单池的最高输出点。吞吐完全相同时依次选 TTFT p90 更低、DRAM 更少、SSD 更少的配置。标为「已过载」的行列出该档已测的最高吞吐，以便判断增加并发的代价。每个点为一次固定 trace 顺序和随机种子的模拟，小数位上的排名仅描述这一窗口。

{best_table}

## 容量、回读与批量

下表固定各 trace 最高通过档的并发与布局。每格为**输出 tok/s/卡 / TTFT p90 秒**，† 表示触发过载条件。相邻容量的值完全相同时，前沿 CSV 保留所有并列配置。

{capacity_table}

{capacity_text}

各负载的选中点如下。命中比例以完整 prompt 为分母，回读为物理链路上的每卡平均速率。批量为一次节点迭代实际并行 decode 的请求数。

{cost_table}

{cost_text}

## 吞吐与 TTFT 前沿

在每条 trace 内比较通过检查的点。如果另一点吞吐至少相同、TTFT p90 至少同样短，且至少一项严格更好，则前一点被支配。表中同一吞吐和延迟只列存储需求最少的一组配置。交互图可切换并发以及 p50、p90；逐点文件还给出每个并发档含过载点的前沿。[前沿 CSV](logs/20261204_tiered_trace/frontier.csv)

{front_table}

{front_text}

## 与第一轮同负载比较

{comparison_intro}

{comparison_table}

v3.1 c50 的 TP8 在 HBM-only 配置下每卡实际 prefill 5,683 tok/s，加上输出后总计约 5,722 tok/s。加 150 GB DRAM 和 64 TB SSD 后，只需 prefill 312 tok/s，输出从约 39 升至 124 tok/s。总处理量的下降来自少算了重复前缀。

**DP8 补充对照。** 表内配置均为 150 GB/卡 DRAM 和 64 TB/节点 SSD，仅跑两条 trace 的最低两档。v3.1 c50、c100 分别有 2、3 个请求达到 9 GB HBM 单池放不下的长度，仿真结束时仍未产生首 token。两档最长请求分别为 496,796 和 613,943 token，单池容量为 484,800 token。其余请求的延迟分位数仍按实际产出报告。DP8 单列，不参加三种主布局的排名。

{dp8_table}

## 两轮覆盖与剪枝

{coverage_text} 第一轮逐格运行 DRAM 0、150、600 GB/卡和 SSD 0、16 TB/节点的组合。第二轮对有任一粗扫点通过的布局和负载补齐 4 × 4 容量网格。同一配置若较低负载已过载，就停止继续加压。一个布局在本档全部粗扫点过载时，仅检查 600 GB + 64 TB 的最大容量，直至其较低档也过载。已完成的先导点一律保留。剪枝依据为实际过载，未根据小幅吞吐差距推断其余容量的排名。

{selection_table}

过载的主判据为首 token 落窗请求的 TTFT p50 超过 30 s。队列判据每分钟在中点采样等待 prefill 的请求数，将两小时窗口分成四段；若四段均值逐段增加，且最后半小时的 p10 大于最初半小时的 p90，则标为队列持续增长。已跑点保留四段均值、窗口末等待数和最老等待时长。对过载点，已产生首 token 的请求分位数应与未获服务的请求数一并阅读。[逐格测量与剪枝原因](logs/20261204_tiered_trace/cells.csv)

{method}

{audit}
