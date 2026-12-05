"""Assemble the archived 8192-token capacity study from its finished tables."""
from pathlib import Path
import re
d=Path(__file__).resolve().parent
def src(name):return (d/name).read_text().strip()
vals={k:src(k+'.md') for k in ['best_table','cost_table','capacity_table','front_table','comparison_table','dp8_table','selection_table','method']}
vals.update(
 headline='在固定 8,192-token 批量预算下，AgentX 通过过载检查的最高档为 c128，DPA-TPW g4 每卡输出 359.2 tok/s。v3.1 的最高通过档为 c200，同一布局每卡输出 459.1 tok/s。两点都只需 4 TB/节点的 SSD。延迟优先时，两条 trace 均有吞吐接近、TTFT p90 明显更短的 g8 配置。',
 capacity_text='AgentX c128 和 v3.1 c200 在 g4 上加 4 TB SSD 后，吞吐和 TTFT 都显著改善。两点的 SSD 从 4 TB 增至 16 或 64 TB 时，吞吐与 p90 完全相同。AgentX c64 则不同，g4 用 150 GB/卡 DRAM 就达到 262.8 tok/s/卡，再加 SSD 或增大 DRAM，十二组结果完全相同。SSD-only 使用每轮写穿，带 DRAM 的 SSD 配置采用驱逐写入；这些差异涵盖容量和写入方式。模拟未计写入争用，因此 SSD-only 结果受这一假设约束。',
 cost_text='在 AgentX c128 的 TP8 上，即使使用 600 GB/卡 DRAM 和 16 TB SSD，仍有 95.7% 的 HBM KV 预算被不可驱逐的状态占用。93.7% 的 prompt token 从 DRAM 命中，decode 批量中位数仍只有 18，TTFT p50 为 70.2 s。相同容量的 g8 在 c128 的不可驱逐占用为 69.6%，到 c256 上升至 95.9%。主机层能省掉前缀重算，活跃请求和 verify 批量仍受 HBM 与调度预算约束。',
 front_text='以 AgentX c128 为例，g8 加 4 TB SSD 达到 352.8 tok/s/卡，距 g4 的最高吞吐仅 1.8%，TTFT p90 从 6.03 s 降至 2.66 s。v3.1 c200 的 g8 加 300 GB/卡 DRAM、无 SSD，可在 4.42 s 的 TTFT p90 下达到 457.6 tok/s/卡，距最高吞吐约 0.3%。',
 comparison_intro=src('comparison-intro.md')+' 八个 HBM-only 对照点与第一轮的输出差值均小于 0.001 tok/s/卡。',
 coverage_text='三种主布局共有 384 个候选格。实际跑了 286 格，其中粗扫 144 格、细扫 142 格；98 格剪枝。另跑 6 个 DP8 对照。粗扫中 70 格通过，73 格触发 TTFT 门槛，另 1 格触发队列门槛。',
 audit='容量扫描的 292 次仿真均达到三小时上限。窗口内共计 31,414,580 次迭代，所有成本树都能还原迭代总时长，最大差异为 0.000183 ms。逐 token 时间戳与独立累计输出计数的最大差值为 0.0017 tok/s/卡。所有迭代至少有一个算子使用实测表外推，缺少覆盖的迭代数为零。结果是基于 B200 内核时间与预设 HBM 预算的模拟值。'
)
text=src('capacity-template.md').format(**vals)+'\n'
if __name__=='__main__':
    (d/'tier_section.md').write_text(text)
    (d/'capacity-report.md').write_text(re.sub(r'\]\((?!https?://)','](../../',text))
