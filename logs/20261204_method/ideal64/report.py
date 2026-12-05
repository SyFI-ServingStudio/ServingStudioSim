"""Produce a clearly scoped checkpoint report from the audited result tables."""

from common import HERE, records
from collections import Counter


def report():
    pts = records(HERE / "points.csv")
    batch = records(HERE / "batch.csv")
    comp = records(HERE / "gap_vs_8.csv")
    blocks = records(HERE / "blocks.csv")
    roof = records(HERE / "moe_roof.csv")
    real = [x for x in batch if int(x["copies"]) == 1]
    synthetic = [x for x in batch if int(x["copies"]) > 1]
    valid = [x for x in pts if x["N"] == "64" and x["ideal"]]
    status = Counter(x["state"] for x in pts if x["N"] == "64")
    headline = []
    for r in valid:
        if r["layout"] == "owner_g8" and r["k"] == "8" and r["target"] == "100":
            tr = "AgentX" if r["trace"] == "agentx" else "TraceLab v3.1"
            headline.append(
                f"{tr} 的实际成本为 {float(r['real']):.4f}，同批理想为 {float(r['ideal']):.4f}"
            )
    overview = (
        (
            "在每用户 100 tok/s 的 owner g8、k8 点，"
            + "。".join(headline)
            + "。单位均为 GPU·ms/输出 token，实际成本含 ESTIMATED EP64 计时。"
        )
        if headline
        else ""
    )
    lines = [
        "# MiniMax-M4 在 EP64 批量下的 decode 理想参考（交接检查点）",
        "",
        overview,
        "",
        f"本次完成 {len(real)} 个 EP64 源坐标、{len(synthetic)} 个纯理想扩批点的全步计价。速度表的 64 个布局／深度／负载／目标组合中，{len(valid)} 个已得到配对结果。另有 {status['未达到']} 个组合达不到门槛，{status['未归约']} 个缺少端点归约。各组合状态见 [points.csv](points.csv)。图中每个已完成坐标均可查看源运行与分块成本。[离线图表](charts.html)",
        "",
        "## 同速度的成本",
        "",
        "本节 EP64 实际成本及其差额均含 **ESTIMATED EP64** 计时。单位为 GPU·ms/输出 token。85、100、140 取各布局的非支配吞吐前沿。若全部前沿点快于门槛，列出最低成本端点的实际速度。目标超过全部合格坐标时留空。各布局拐点取每千请求成本在最低值 110% 以内的最快点。",
        "",
        "| 完整负载 | k | 布局 | 目标 | 实际速度 | 请求/步 | 实际 | 理想 EP1 | 理想/下限 | 最大额外开销（GPU·ms/token） |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]

    def trace(r):
        return "AgentX" if r["trace"] == "agentx" else "TraceLab v3.1"

    for r in valid:
        loss = next(
            x
            for x in blocks
            if x["N"] == "64"
            and all(r[k] == x[k] for k in ("trace", "layout", "k", "target"))
            and x["rank"] == "1"
        )
        lines.append(
            f"| {trace(r)} | {r['k']} | {r['layout']} | {r['target'].replace('knee', '拐点')} | {float(r['speed']):.1f} | {float(r['req_step']):,.0f} | {float(r['real']):.4f} | {float(r['ideal']):.4f} | {float(r['floor_multiple']):.2f}× | {loss['block']} +{float(loss['gap']):.4f} |"
        )
    lines += [
        "",
        "实际吞吐以输出 token 计。报告的 1,589 tok/s/chip 用作 100 tok/s/user 的外部参考。本表实际吞吐为 1,000 / 实际成本，逐点比值见 points.csv。插值先按源前沿混合相邻端点的每秒输出与每秒 GPU 时间，再除以混合后的输出数。",
        "",
        "## 批量、效率和容量",
        "",
        "| 完整负载 | k | 同步复制份数 | 请求/步 | 执行行/步 | 每专家行/步 | 目标 KV（TB） | 草稿 KV（TB） | 理想成本 | TFLOPS/GPU | FLOP 下限 | 理想/下限 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected = sorted(
        (x for x in real if x["layout"] == "owner_g8"),
        key=lambda x: (x["trace"], x["k"], -int(x["concurrency"])),
    )
    counts = set()
    for r in selected + synthetic:
        item = (r["trace"], r["k"], r["copies"])
        if item in counts:
            continue
        counts.add(item)
        lines.append(
            f"| {trace(r)} | {r['k']} | {r['copies']} | {float(r['req_step']):,.0f} | {float(r['rows_step']):,.0f} | {float(r['useful_rows_per_expert']):.1f} | {float(r['logical_target_KV_bytes']) / 1e12:.2f} | {float(r['logical_draft_KV_bytes']) / 1e12:.2f} | {float(r['ideal_cost']):.4f} | {float(r['effective_TF']):,.0f} | {float(r['floor']):.4f} | {float(r['floor_multiple']):.2f}× |"
        )
    lines += [
        "",
        "表中单份取已有 owner g8 的高负载坐标，扩批的源端点和复制份数见 batch.csv。对整步复制输入和实际输出，保持长度分布、接受率、混合到达和步序。有效 FLOPs 只计目标模型的矩阵工作，分母计入 DSpark、逐元素算子和全部计费时间。每点 FLOP 下限等于该点 GFLOP/输出 token 除以 4,160 TFLOPS。",
        "",
        "目标 KV 按每个请求最后一行的可见长度与模型每 token 字节计。DSpark 按每请求至多 32,768 token、20,480 B/token 另计。表中给逻辑容量。TP8 的 MQA KV 在八张卡上有八份。batch.csv 另给实际布局的复制后目标 KV、源布局的总目标预算及最大步需求。总字节超过预算即可排除部署。字节低于预算仍需满足单 rank 的页分配和草稿槽约束。",
        "",
        "## 八卡差距与单层 MoE",
        "",
    ]
    for r in synthetic:
        if r["copies"] == "4":
            pieces = [
                b
                for b in records(HERE / "endpoint_blocks.csv")
                if b["run"] == r["run"] and b["copies"] == "4"
            ]
            pieces.sort(key=lambda x: float(x["ideal"]), reverse=True)
            lines.insert(
                -2,
                f"{trace(r)} 扩至 {float(r['req_step']):,.0f} 请求/步时，理想成本为 {float(r['ideal_cost']):.4f}，是逐点 FLOP 下限的 {float(r['floor_multiple']):.2f} 倍。"
                + "成本最高的三块为 "
                + "、".join(f"{p['block']}（{float(p['ideal']):.4f}）" for p in pieces[:3])
                + "，单位为 GPU·ms/输出 token。",
            )
            lines.insert(-2, "")
    for c in comp:
        if c["layout"] == "owner_g8" and c["k"] == "8" and c["target"] == "knee":
            lines.append(
                f"- {trace(c)} 完整负载，owner g8 的 k8 拐点。理想成本由八卡同批的 {float(c['ideal8']):.4f} 降至 {float(c['ideal64']):.4f}，消除了八卡理想成本距其 FLOP 下限的 {100 * float(c['ideal_excess_removed']):.1f}%。实际（ESTIMATED EP64）减配对理想的差额从 {float(c['deployment_gap8']):.4f} 变为 {float(c['deployment_gap64']):.4f} GPU·ms/token。"
            )
    cross = next((x for x in roof if float(x["compute_ms"]) >= float(x["memory_ms"])), None)
    if cross:
        lines += [
            "",
            f"按单层有效工作和运算字节计算，在已测行数中，M={int(cross['rows']):,} 首次出现 MMA 时间下限超过 HBM 读取下限（分别为 {float(cross['compute_ms']):.3f} 与 {float(cross['memory_ms']):.3f} ms）。该形状实测 {float(cross['ms']):.3f} ms，对应 {float(cross['tflops']):,.0f} TFLOPS。此交叉由 4,160 TFLOPS 与 7.58 TB/s 得出。端到端还要支付其他块。单层测量不足以确定端到端渐近值。[逐形状结果](moe_roof.csv)",
        ]
    lines += [
        "",
        "8 卡完整 trace 与 DP8 可容纳子集的拐点分别取自 cx-ideal 的 blocks.csv。常引用的 0.80–0.82 来自 k8 可容纳子集，图中完整 trace 的 8 卡参照另列。gap_vs_8.csv 以完整 trace 八卡 owner g8 为基线，同时报告理想超出工作量下限的差额及实际部署超出配对理想的差额，两者以各自八卡差额归一化。",
        "",
        "## 方法与计时边界",
        "",
        "1. 实际列采用 GB300 NVL72 单域的 64 卡布局、B300 容量和 B200 计时。缩专家数、最忙 rank 修正的 MegaMoE 代理只出现在实际列，统一标记 ESTIMATED EP64。实际树中的 Max/Parallel 按参与 rank 的平均有效工作归类，剩余计费时间计入等待/空闲。融合在 MegaMoE 或草稿内的通信保留在相应块。",
        "2. 理想列只读取单张 B200 的 EP1 测量。MegaMoE 使用 384 个本地 routed 专家、top-4 和一个共享专家，引用 8eaab6c6 的 55 个测点与 ep1_moe_large.csv 的大 M 实测。GEMM 不切分，attention、indexer、DSpark 使用合并批。EP64 仅提供请求、逐请求 KV、验证宽度、步序和实际输出分母。理想设备的整模型和 KV 常驻，设备耗时为整批单卡时间 / 64，按 64 卡计费。通信、等待和空闲均为零。",
        "3. 重放覆盖 [1 h, 3 h) 所有迭代，按跨窗步的重叠比例计费。源配置的请求数、输出数、模拟结束时间和全部已记录的迭代号、起始时间及单步耗时均复核一致。新请求的单行和已有请求的 k0/k8 验证行分别保存。工作量分子逐行按可见上下文累计。源运行的实际输出时间戳归约给出分母。",
        "4. 原始离散网格内采用 cx-ideal 的同后端邻点按 FLOPs 或字节换算。超过最大实测 M 时以匹配形状的最大 M 为锚，增加的时间至少覆盖新增 FLOPs 或字节的持续速率下限，FP8 上限 2,526 TFLOPS、BF16 1,403 TFLOPS、拷贝 6.943 TB/s，来自 gpu/spec.json。本轮 MSA2 测试将逻辑请求映射到最多约 1 GiB 的合成页池，页表可能复用。DSpark 大请求数 FA4 的本轮测量因镜像缺少 vLLM 未取得数据，该项显式外推。ideal_kernels.csv 给出含离格调用的逐槽成本。",
        "",
        "[逐块比值、绝对差、排名](blocks.csv) · [单卡实测锚点](ep1_anchors.json) · [源文件修改时间与 SHA-256](sources.csv) · [未完成项及接手命令](HANDOFF.md)",
    ]
    (HERE / "FINAL.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
