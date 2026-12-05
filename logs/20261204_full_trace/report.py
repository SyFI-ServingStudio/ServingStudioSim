"""Assemble FINAL.md from the verified sweep and its measurement definitions."""
import csv
import json
from pathlib import Path

d = Path(__file__).resolve().parent
rows = list(csv.DictReader((d/"metrics.csv").open()))
audit = json.loads((d/"audit.json").read_text())
def point(t, layout, c, kv="base"):
    return next({k:float(v) for k,v in row.items() if k not in ["trace","kv_mode","layout"]} for row in rows
                if (row["trace"],row["layout"],int(row["concurrency"]),row["kv_mode"])==(t,layout,c,kv))

def pair(trace, c, mode="base"):
    return [point(trace,l,c,mode) for l in ["tp8","owner_g8"]]

t8,g8=pair("agentx",8)
t16,g16=pair("agentx",16)
t32,g32=pair("agentx",32)
t64,g64=pair("agentx",64)
t25,g25=pair("v31",25)
t50,g50=pair("v31",50)
ti,gi=pair("agentx",64,"1000GB")
vi,vg=pair("v31",50,"1000GB")
intro=f"""# MiniMax-M4 共置推理的 KV 容量与输出吞吐

**预设 KV 预算下，DPA-TPW 的容量优势从 AgentX c32 和 TraceLab v3.1 c50 开始同时体现为吞吐提升和首 token 延迟下降。** 在 AgentX c32，g8 相对 TP8 把前缀命中率从 {t32['hit_pct']:.2f}% 提高到 {g32['hit_pct']:.2f}%，每卡输出从 {t32['output_tps']:.1f} 提高到 {g32['output_tps']:.1f} tok/s，TTFT p90 从 {t32['ttft_p90_ms']/1000:.1f} s 降至 {g32['ttft_p90_ms']/1000:.2f} s。到 c64，g8 的每卡输出为 TP8 的 {g64['output_tps']/t64['output_tps']:.2f} 倍。v3.1 c50 上对应为 {g50['output_tps']/t50['output_tps']:.2f} 倍，TTFT p90 从 {t50['ttft_p90_ms']/1000:.1f} s 降至 {g50['ttft_p90_ms']/1000:.3f} s。

全部 42 个点都使用 **B200 实测内核时间**。其中 28 个点采用 B300 预设的 KV 预算，另 14 个点将每卡 KV 扩至 1,000 GB。M4 权重及运行时内存超过八张 B200 的可用 HBM。表内数值是八卡单节点的 CPU 模拟预测，B300 实机延迟尚待测量。

- **TP8 适合前缀能留在缓存中的负载。** AgentX c8 上，TP8 和 g8 每卡分别输出 {t8['output_tps']:.1f} 和 {g8['output_tps']:.1f} tok/s，TP8 的 TTFT p90 为 {t8['ttft_p90_ms']/1000:.3f} s，g8 为 {g8['ttft_p90_ms']/1000:.3f} s。到 c16，TP8 仍有较高吞吐（{t16['output_tps']:.1f} 对 {g16['output_tps']:.1f}），但 g8 的 TTFT p90 已较低（{g16['ttft_p90_ms']/1000:.2f} 对 {t16['ttft_p90_ms']/1000:.2f} s）。v3.1 c25 上，TP8 的吞吐和尾延迟同时领先 g8。
- **扩容对照解释了高并发下的排名变化。** 把每卡 KV 预算设为 1,000 GB 后，AgentX c64 的 TP8 从 {t64['output_tps']:.1f} 升到 {ti['output_tps']:.1f} tok/s/GPU，g8 从 {g64['output_tps']:.1f} 升到 {gi['output_tps']:.1f}。此时 TP8 的 TTFT p90 为 {ti['ttft_p90_ms']/1000:.2f} s，低于 g8 的 {gi['ttft_p90_ms']/1000:.2f} s。v3.1 c50 扩容后两者的吞吐接近（{vi['output_tps']:.1f} 与 {vg['output_tps']:.1f}），TP8 的 TTFT p90 仍较低。
- **g4 与 g8 的差距小于两者在缓存不足时对 TP8 的优势。** AgentX c32 上 g4 的吞吐略高于 g8。c64 上 g4 将显式通信份额从 g8 的 29.2% 降至 16.4%，但平均迭代仍为 112.8 ms，高于 g8 的 109.6 ms，g8 的输出吞吐也略高。
"""
method=(d/"method.md").read_text().strip()
tail=f"""## 结果校验与复现

每个点都运行至 180 分钟。统计覆盖窗口内全部 {audit['iterations']:,} 次迭代，五类耗时之和与逐次记录总耗时的最大偏差为 {audit['max_reconcile_ms']:.6f} ms。另用模拟器累计输出计数独立计算窗口吞吐，与表中 GLM 方法的最大差异为 {audit['max_throughput_counter_discrepancy_pct']:.2f}%。缓存命中按 prompt token 加权，CSV 另列以可复用前缀为分母的命中率、保留前缀占 KV 总容量的比例和两个单小时窗口。固定统计窗口内的负载会变动，例如 v3.1 c10 的 g8 在第二、第三小时分别输出 18.7 和 4.0 tok/s/GPU。低并发档位的输出率会受到会话进入和工具等待时刻的影响。[完整精度 CSV](logs/20261204_full_trace/metrics.csv) · [校验记录](logs/20261204_full_trace/audit.json) · [逐点运行目录](logs/20261204_full_trace/runs/)

最终快照 `{audit['final_commit'][:8]}` 含 prefill lane `08b85fcf`（H16 Gluon、H128 FA4 final）、融合 indexer `70617299`、decode lane `6dc70999`（H16 replay 的 1,503 个新 B200 测点、H128 CuTe），以及 AgentX 依赖标签 `b79b5d4d` 和 idle-cap 实现 `2b90b07e`。后一次合并仅改变 H16 decode/verify 的计时行。TP8 的 14 个点全部重跑，其余 28 点的模拟器代码、配置及所用计时行已比对一致。预填充成本采用测量时的输入分布，模型权重和激活不可得。独立的 prefill 校验中，210 个实现与负载形状的组合全部通过。TRTLLM prefill 在 H16 和 H128 各有四项结构性用例失败，包括重复选中末页。[逐实现数值校验](../wt-m4-attn-decode/FINAL.md)[Prefill 实测](tools/msa2-attn/FINAL.md) · [计时行合并](logs/20261204_full_trace/refresh-h16.json)

从该快照和本机工作负载数据出发，在仓库根目录先运行 `uv run python logs/20261204_full_trace/restore_waits.py`，再运行 `bash logs/20261204_full_trace/run.sh` 和 `bash logs/20261204_full_trace/summarize.sh`。最终计划包含 8 个预设、42 个点，按 `--no-gpu --parallelism 8` 运行。release 构建和 `just test-cpu` 通过，Python 6,366 项、Rust 2,010 项通过。[CPU 测试日志](logs/20261204_full_trace/final-gate.log) · [回放预设](logs/20261204_full_trace/presets/) · [原集成报告](logs/20261204_integrate/FINAL.md)
"""
result="\n\n".join([intro.strip(), "## 预设 KV 预算", (d/"base-tables.md").read_text().strip(),
    "## KV 扩容假设（每卡 1,000 GB）", "仅改变 `attn_gpu_memory_gb`。TP8 和 g8 仍各用八卡，同一套 B200 内核时间。1,000 GB 是本次容量对照的有限上限，未计入扩容设备或 KV 搬运开销。",
    (d/"1000GB-tables.md").read_text().strip(),method,tail.strip()])
(d.parents[1]/"FINAL.md").write_text(result+"\n")
