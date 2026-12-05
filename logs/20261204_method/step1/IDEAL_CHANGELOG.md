# Prefill 理想设备计价更正

节点预算为 65,536 行，八卡计费；基线提交 03047361，前一版表保存在 ideal_reference/spec_peak_to_sustained。旧版先以 8K 锚点给出 16.035 ms/层，随后改用 16K 锚点给出 19.408 ms/层。两版均使用了硬件峰值约束。新表 65,536 行的 EP1 MegaMoE 为 28.610 ms/层（linear interpolation between native/external measured EP1 anchors）。

每个新闭环点按变更后的服务时间重跑。完整实测 EP1 优先，物理测点之间插值。超出最大 M 时，从实测点增加 ΔF / 2,526 TFLOP/s；BF16 gate 的增量上限为 1,403 TFLOP/s。完整 GEMM 在实际形状有测点时直接使用实测结果。

| 负载 | 点 | 旧 → 新 MoE GPU·s/1M | 旧 → 新总 GPU·s/1M | 旧 → 新 req/s/GPU |
| --- | --- | ---: | ---: | ---: |
| agentx | TTFT 1 s | 19.153 → 28.210 | 63.362 → 72.438 | 3.349 → 2.856 |
| agentx | saturation | 19.153 → 28.210 | 63.149 → 72.405 | 3.743 → 3.240 |
| v31 | TTFT 1 s | 19.153 → 28.210 | 62.173 → 71.325 | 3.900 → 3.102 |
| v31 | observed peak | 19.154 → 28.210 | 62.420 → 71.471 | 1.827 → 1.883 |

[每个操作点的延迟、吞吐与成本差](ideal_changes.csv) · [实测 EP1 行](ideal_ep1_anchors.csv) · [逐形状计价](ideal_pricing.csv)
