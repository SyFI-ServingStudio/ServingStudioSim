"""Build the step-6 report, preserving the full original capacity study as an appendix."""
from pathlib import Path
import csv,json,re
from render import n,layout,name
p=Path(__file__).resolve().parent
d=p.parent;root=d.parents[1]
def read(x):return list(csv.DictReader(x.open()))
def txt(x):return x.read_text().strip()
def best(t,c):return next(r for r in read(p/'best.csv') if r['trace']==t and r['concurrency']==str(c))
def report():
    ax=best('agentx',256);v=best('v31',400)
    pairs=read(p/'srpt_pairs.csv')
    gains=sum(n(r,'on_out_tps')>n(r,'best_off_out_tps') for r in pairs)
    latency=sum(n(r,'on_ttft_p90_s')<n(r,'off_ttft_p90_s') for r in pairs)
    chosen=sum(int(r['selected_srpt']) for r in pairs)
    s=next(r for r in pairs if r['trace']=='agentx' and r['concurrency']=='256' and r['layout']=='owner_g4')
    lo=best('v31',100);audit=json.loads((d/'full-audit.json').read_text())
    title='# MiniMax-M4 共置推理的批量预算、SRPT 与分层前缀缓存'
    head=f"""**8,192-token 预算低估了高并发 DPA-TPW 的吞吐。** 固定布局、前缀缓存和请求顺序，仅将每 rank 预算缩至 1,024、保持 SRPT 关闭，AgentX g4 c256 的输出就从 358.5 升至 649.1 tok/s/卡（+81.0%），TTFT p50 从 51.8 降至 21.5 s。v3.1 g4 c400 的输出从 511.7 升至 628.5（+22.8%），TTFT p50 从 42.9 降至 28.8 s。两个负载均因此通过 30 s 门槛。在 AgentX g4 c256 再开启 SRPT，输出达到 694.9 tok/s/卡；v3.1 g4 c400 的最大输出仍是关闭 SRPT 的 628.5 tok/s/卡。两者在长请求等待上有明显差异。

[批量预算与每用户速度交互图](logs/20261204_tiered_trace/mbt/scheduler.html) · [114 个预算与 SRPT 配置](logs/20261204_tiered_trace/mbt/metrics.csv) · [两项扫描合并后的逐点数据](logs/20261204_tiered_trace/all_points.csv) · [全部八档的最优配置](logs/20261204_tiered_trace/best_all.csv)

## 六个负载的批量预算结果

下表各点先通过过载与单请求容量检查，再按每卡输出吞吐选取。「计算」是实际 prefill 加输出；「含缓存」和 req/s 使用第 60–180 分钟内完成的请求。每用户速度为 1,000 / 每请求 TPOT p90（ms）。表中的 TTFT 也取完成请求，以便同方法页对齐。原始逐 token 间隔的 p90 倒数和首 token 落窗的 TTFT 在 CSV 中单列。1,024 是本轮测试的最低预算。缓存先按 8,192 档选取，因此“最优”限于实跑组合，更小预算下的全部缓存容量并未重新交叉扫描。

{txt(p/'best_table.md')}

## 长 prefill 如何影响 decode

AgentX g8 c128 在 8,192 档平均每次迭代有 105.9 个 decode 请求。纯 decode 迭代平均 53.2 ms，含 prefill 的迭代平均 354.4 ms。后者只占迭代数的 38.3%，却占 GPU 忙时的 80.5%。含 prefill 的迭代中，最慢 rank 的 prefill attention 时间 p90 为 77.1 ms，indexer 时间 p90 为 41.3 ms，均已乘回目标层数。这个成本差可以从各 rank 的实测内核时间模型直接看到。

{txt(p/'hypothesis_table.md')}

¹ 每个含 prefill 迭代中，取最重 rank 的 prefill token 总数，再取跨迭代 p90。一个 rank 可同时处理多个请求的 chunk。此组固定 DRAM 0 GB/卡、SSD 4 TB/节点；8,192 档与所提 16 TB 配置的吞吐及 TTFT 完全相同。

从 8,192 降至 1,024、SRPT 关闭时，这个点的平均 decode 批量从 105.9 **降至** 84.3，但迭代更短，每卡输出从 352.8 升至 454.2。均匀摊到所有 rank 的同步时间损失从每步 26.4 降至 11.2 ms。同期每卡逻辑吞吐从 36,316 升至 48,169 tok/s，实际计算吞吐从 2,360 升至 3,229 tok/s，MFU 代理从 6.92% 升至 9.47%。1,024 档纯 decode 仍有 62.9% 时间落在 MoE；混合负载下，缩短阻塞其他 rank 的 prefill 同样能提高输出。

## SRPT、尾延迟与剩余失衡

24 组同布局、同容量、同预算对照中，SRPT 使 {latency} 组的首 token 落窗 TTFT p90 下降、{gains} 组的输出吞吐上升；依照过载及吞吐标准，有 {chosen} 组选择开启。AgentX g4 c256 的 SRPT 关 / 开输出为 {n(s,'best_off_out_tps'):.1f} / {n(s,'on_out_tps'):.1f} tok/s/卡，对应 TTFT p90 为 {n(s,'off_ttft_p90_s'):.1f} / {n(s,'on_ttft_p90_s'):.1f} s。在 v3.1 g4 c400，SRPT 把完成请求的 TTFT p90 从 49.41 s 降至 26.45 s，但均值从 31.13 s 升至 32.52 s。窗口末最老的待 prefill 请求已等待 10,706 s（关闭时 66.6 s）；AgentX g4 c256 对应为 10,035 s 和 71.5 s。优先短 prefill 改善了多数请求的体验，少数请求则等到了接近三小时。v3.1 c100 的 g4 在 SRPT 关闭时，四档输出仅在 247.3–247.7 tok/s/卡之间变化。[24 组布局与 SRPT 配对表](logs/20261204_tiered_trace/mbt/layout_results.md) · [完成请求的吞吐、速度、TTFT 三指标前沿](logs/20261204_tiered_trace/mbt/method_frontier.csv)

{txt(p/'iteration_table.md')}

上表的 prefill rank 数及失衡只在含 prefill 的迭代上平均。同步损失一列以所有迭代的 GPU 忙时为分母。每个点的全部迭代与纯 decode 的五项时间拆分、批量分布和回读量均保留。[逐点成本与方法页指标](logs/20261204_tiered_trace/mbt/metrics.csv) · [批量直方图](logs/20261204_tiered_trace/mbt/decode_batch.csv) · [所有配置的吞吐–TTFT 前沿](logs/20261204_tiered_trace/frontier_all.csv)

## 调度实验设计与校验

{txt(p/'method.md')}

共核验 {audit['unique_runs']} 个互异的三小时模拟，包括 114 个预算/SRPT 点及其容量与后端对照；重复引用同一原始运行只计一次。合计 {audit['iterations']:,} 个窗口内迭代。各点均通过迭代成本核对。其中 {audit['extrapolated']:,} 个迭代至少含一个需要外推的算子，缺少覆盖的迭代数为 {audit['uncovered']}。全部吞吐及延迟均为 B200 实测内核计时与 B300 预设显存预算下的 CPU 模拟预测。新增模拟实际并发上限为 {audit['max_mbt_parallelism']}，主机剩余内存抽样最小值为 {audit['min_sampled_free_GiB']} GiB。最终 CPU 测试通过 6,371 项 Python、2,018 项 Rust 和 9 项预设检查。[总体验证](logs/20261204_tiered_trace/full-audit.json) · [最终测试](logs/20261204_tiered_trace/mbt/final-tests.log)

## 固定 8,192-token 预算的缓存容量扫描

下文保留独立容量实验的全部表格。其过载结论适用于 8,192-token 预算。批量实验覆盖六档负载，AgentX c512 和 v3.1 c50 仅有容量结果。[合并最优表](logs/20261204_tiered_trace/best_all.csv) · [容量扫描原表](logs/20261204_tiered_trace/capacity-report.md)
"""
    cap=txt(d/'tier_section.md').split('\n',1)[1].strip()
    cap=re.sub(r'^## ', '### ',cap,flags=re.M)
    full=title+'\n\n'+head+'\n'+cap+'\n'
    (root/'FINAL.md').write_text(full)
    (d/'FINAL.md').write_text(re.sub(r'\]\((?!https?://)','](../../',full))
if __name__=='__main__':report()
