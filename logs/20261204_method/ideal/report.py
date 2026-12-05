"""Render the Chinese result tables from the same rows embedded in the charts."""

from collections import defaultdict
import sqlite3
from pathlib import Path
from select_points import read

D = Path(__file__).resolve().parent
NAMES = {
    "agentx": "AgentX",
    "v31": "TraceLab v3.1",
    "tp8": "TP8",
    "dp8": "DP8",
    "owner_g8": "owner g8",
    "owner_g4": "owner g4",
    "pp8": "PP8",
    "pp8_4k": "PP8（4K）",
    "TTFT 1 s": "TTFT 1 秒",
    "saturation": "饱和",
    "observed peak": "观测峰值",
    "rank_wait": "rank 等待",
    "stage_bubble": "流水气泡",
    "pipe_transfer_only": "流水传输",
    "prefix tier reads": "未重叠前缀读取",
    "idle": "空闲",
    "collectives": "集合通信",
    "draft": "草稿",
    "comm": "显式通信",
    "other": "其他",
    "attention": "MSA2 attention",
    "waiting/idle": "等待/空闲",
}
NAMES.update({f"cp{x}": f"CP–TP g{x}" for x in [1, 2, 4, 8]})


def name(k):
    return NAMES.get(k, k)


def key(r):
    return tuple(r[k] for k in ("stage", "trace", "cohort", "k", "point", "layout"))


def f(x, n=2):
    return f"{float(x):,.{n}f}" if x not in ("", None) else "—"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join("---" for _ in headers) + "|",
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def main():
    bars = read(D / "bars.csv")
    blocks = read(D / "blocks.csv")
    rates = read(D / "tflops.csv")
    counts = read(D / "useful_flops.csv")
    total = {(key(r), r["side"]): r for r in rates if r["block"] == "total"}
    cells = defaultdict(list)
    for r in blocks:
        cells[key(r)].append(r)

    def losses(r, n=2):
        rows = sorted((c for c in cells[key(r)] if c["loss_rank"]), key=lambda c: int(c["loss_rank"]))
        return "、".join(
            f"{name(c['block'])} +{f(c['delta'], 1 if r['stage'] == 'prefill' else 3)}" for c in rows[:n]
        )

    def rate(r, side):
        return total[key(r), side]["tflops_gpu_contribution"]

    def tfpair(r):
        return f(rate(r, "real"), 0) + " / " + f(rate(r, "ideal"), 0)

    def peak_pair(r, field):
        return " / ".join(f(total[key(r), side][field], 1) for side in ("real", "ideal"))

    sec = ["# MiniMax-M4 的理想参考与八卡有效算力"]
    pre = [r for r in bars if r["stage"] == "prefill" and r["real"]]
    have = {(r["trace"], r["layout"]) for r in pre if r["point"] == "TTFT 1 s"}
    missing = [
        f"{name(t)} {name(l)}"
        for t in ("agentx", "v31")
        for l in ("owner_g4", "owner_g8")
        if (t, l) not in have
    ]
    if missing:
        sec.append(
            "**阶段性版本。** Step 1 的投影网格修复正在重跑，尚待一秒交点：" + "、".join(missing) + "。"
        )
    top = []
    for trace in ["agentx", "v31"]:
        pts = [r for r in pre if r["trace"] == trace and r["point"] == "saturation"]
        if pts:
            x = min(pts, key=lambda r: float(r["real"]))
            top.append(
                f"{name(trace)} 的 {name(x['layout'])} 为 {f(x['real'], 1)}，理想参考（{name(x['ideal_point'])}）为 {f(x['ideal'], 1)} GPU·s/百万执行 token（有效算力 {tfpair(x)} TFLOPS/GPU）"
            )
    if top:
        sec.append("在满足 Step 1 饱和条件的预填充布局中，" + "。".join(top) + "。")
    sec.append(
        "在完整 AgentX 的 k8 成本拐点（88.9 tok/s/user），owner g8 每个输出 token 花费 1.446 GPU·ms，同批理想参考花费 1.051 GPU·ms。按相同的目标模型工作量计算，两者分别达到 **237 和 326 TFLOPS/GPU**，相当于额定密集 FP8 峰值的 5.27% 和 7.25%，或紧凑 MMA 实测值的 5.70% 和 7.84%。0.395 GPU·ms 的差额中，显式通信占 0.116，MoE 占 0.095。"
    )
    sec.append(
        "离线图可以切换 trace、成本与有效算力。每个可比操作点均给出实际值、配对理想值、差值、比值和运行目录。分块排名只列实际多花的时间。理想块更慢的单元格单列核查。[交互图](charts.html) · [操作点总表](bars.csv) · [逐块成本](blocks.csv) · [有效算力](tflops.csv) · [反向差额](violations.csv)"
    )
    if pre:
        sec.append("## Prefill")
        sec.append(
            "以下成本单位均为 GPU·s/百万实际执行的 prefill token。TTFT 取低负载分支的第一个平均 1 秒交点。饱和点沿用 Step 1 的忙碌率、吞吐稳定性和队列时限条件，再取达到合格峰值 98% 的最小并发。Step 1 为理想设备独立闭环选点，再将该点窗口内已完成请求按完成顺序打包，每批最多 65,536 行，在 TP1/EP1 上重新计内核时间。理想的 TFLOPS 和外推标记均来自这份打包日志。因此不同布局的 batch、命中前缀和执行行的上下文分布可以不同。"
        )
        refs = {}
        for r in pre:
            refs[r["trace"], r["ideal_point"]] = r
        sec.append(
            "理想柱采用完美装批后的成本。下表保留同一操作点按到达顺序实际成批时的内核成本，单位均为 GPU·s/百万 token。"
        )
        sec.append(
            table(
                ["负载", "理想操作点", "闭环实际成批", "完美装批（图中理想柱）", "完美装批 TFLOPS/GPU"],
                [
                    [name(t), name(op), f(r["closed_loop_ideal_cost"]), f(r["ideal"]), f(rate(r, "ideal"), 0)]
                    for (t, op), r in sorted(refs.items())
                ],
            )
        )
        for trace in ["agentx", "v31"]:
            rows = []
            for r in sorted(
                (r for r in pre if r["trace"] == trace), key=lambda r: (r["point"] != "TTFT 1 s", r["layout"])
            ):
                rows.append(
                    [
                        name(r["point"]),
                        name(r["ideal_point"]),
                        name(r["layout"]),
                        f(r["real"], 1),
                        f(r["ideal"], 1),
                        f(r["real_over_ideal"]),
                        tfpair(r),
                        peak_pair(r, "pct_fp8_peak"),
                        peak_pair(r, "pct_tight_mma"),
                        losses(r),
                    ]
                )
            sec.append("### " + name(trace))
            sec.append(
                table(
                    [
                        "实际操作点",
                        "理想操作点",
                        "布局",
                        "实际成本",
                        "理想成本",
                        "实际 / 理想",
                        "TFLOPS/GPU（实 / 理）",
                        "额定峰值 %（实 / 理）",
                        "实测 MMA %（实 / 理）",
                        "最大的两项成本差",
                    ],
                    rows,
                )
            )
        neg = [r for r in blocks if r["stage"] == "prefill" and int(r["ideal_slower"])]
        if neg:
            worst = sorted(neg, key=lambda x: float(x["delta"]))[:4]
            sec.append(
                f"**逐块下界检查有 {len(neg)} 个反例。** 最大的反向差额依次为 "
                + "、".join(
                    f"{name(r['trace'])} {name(r['layout'])} {name(r['point'])} 的 {name(r['block'])}（实际 {f(r['real'])}，理想 {f(r['ideal'])}）"
                    for r in worst
                )
                + "。这些操作点不能把独立闭环参考当作逐块下界。相同 TTFT 或吞吐条件仍允许每步批量、每执行行的上下文及内核形状发生变化。差额保留原值。[全部反例](violations.csv)"
            )
            audit = read(D / "gemm_inversion.csv")
            parts = sorted(audit, key=lambda v: float(v["delta"]))[:2]
            component = {"Q/KV and index projections": "Q/KV 与索引投影", "o_proj": "注意力输出投影"}
            sec.append(
                f"对 GEMM 反例最大的 {name(parts[0]['trace'])} {name(parts[0]['layout'])} 进一步拆分，"
                + "，".join(
                    f"{component.get(v['component'], v['component'])}的实际 / 理想成本为 {f(v['real'])} / {f(v['ideal'])}"
                    for v in parts
                )
                + " GPU·s/百万 token。分片的投影和整批单卡投影使用不同的 GEMM 形状，这两个实测形状家族可以有不同的每行耗时。[投影分解](gemm_inversion.csv)"
            )
        else:
            sec.append("在本次选中的 prefill 操作点，各块理想成本均未超过实际成本。")
        sec.append(
            "TraceLab 理想列的高负载比较取 Step 1 发布的操作点，其标签见表中“理想操作点”。主表来自修复饥饿后的 runs_verified。owner 的 MoE 网格覆盖每 rank 8,192 行，投影组的行数上界在 g8/g4 分别为 65,536/32,768。超出实测范围的组形状由 Step 1 另行定价。以 AgentX C1024 为例，g8 的 MegaMoE 为 26.447、路由 gate 为 0.351 GPU·s/百万 token，g4 的两项为 26.448 和 0.351。阶段间传输取计算未覆盖的区间。前缀读取仅计全节点空闲且有 DRAM/SSD 读取的时间，余下部分归空闲。该数值描述时间重叠，单独靠它无法确定每次等待的原因。[投影网格外推明细](../step1/wide_pricing.csv) · [owner 交叉核对](../step1/owner_moe_reconciliation.csv) · [运行及插值权重](selection.csv)"
        )
    sec.append("## Decode")
    sec.append(
        "理想列按每个布局自己的真实 batch 逐步重放。k8 的目标模型每请求验证 9 行，平均每步接受约 4.5 个 token（以源运行的实际输出数计费）。k0 每请求 1 行。计费覆盖第 1–3 小时的全部输出，含新到请求与 decode 混合的迭代。DP8 对比使用相同的可容纳子集。两条完整 trace 的 DP8 缺少完成的窗口样本。"
    )
    sec.append(
        "速度取 1000 / TPOT p90（ms）。85、140 及成本拐点用各布局速度—成本前沿相邻端点插值。若最低成本端点已经快于目标，表中用 † 标明实际速度。这类点只满足门槛。目标超过全部测点时不外推。k0 的两条完整 trace 均达不到 85 或 140，图中增加 55 和 65。k8 增加 120。每个 trace、子集、深度的成本拐点取每千请求成本距最低值 10% 以内的最快实测点。TraceLab 完整 k8 采用指定 points.csv 的原预设拐点（owner g4 c96，草稿容量待验证）。Step 2 按草稿 KV 足额预留另测得 g8 c72、83.2 tok/s/user。[Step 2 报告](../step2/FINAL.md)"
    )
    for trace in ["agentx", "v31"]:
        sec.append("### " + name(trace) + " · DP8 可容纳子集")
        rows = []
        for r in bars:
            if (
                r["stage"] != "decode"
                or r["trace"] != trace
                or r["cohort"] != "fit"
                or r["point"] not in ("85", "140", "knee")
                or (r["k"] == "0" and r["point"] != "knee")
            ):
                continue
            status = r["status"]
            speed = f(r["speed"], 1)
            rows.append(
                [
                    "k" + r["k"],
                    ("拐点 " + f(r["target"], 1) if r["point"] == "knee" else r["point"]),
                    name(r["layout"]),
                    (
                        "最高 " + speed
                        if not r["real"]
                        else speed + ("†" if status == "threshold_only" else "")
                    ),
                    f(r["real"], 3),
                    f(r["ideal"], 3),
                    tfpair(r) if r["real"] else "—",
                    peak_pair(r, "pct_fp8_peak") if r["real"] else "—",
                    peak_pair(r, "pct_tight_mma") if r["real"] else "—",
                    losses(r) if r["real"] else "未达到",
                ]
            )
        sec.append(
            table(
                [
                    "深度",
                    "目标速度",
                    "布局",
                    "实际速度",
                    "实际 GPU·ms/tok",
                    "理想 GPU·ms/tok",
                    "TFLOPS/GPU（实 / 理）",
                    "额定峰值 %（实 / 理）",
                    "实测 MMA %（实 / 理）",
                    "最大的两项成本差",
                ],
                rows,
            )
        )
    sec.append(
        "在两条可容纳子集的 k8 拐点，TP8 和 DP8 的最大正差都来自 MoE，两个 owner 布局的最大正差都来自显式通信。k0 拐点的四种布局均以 MoE 为最大项。草稿内部通信、与 GEMM 或 MoE 融合的通信仍计入相应融合块。显式通信列只列可分开的调用。91 个可比操作点的 728 个块均通过理想成本不高于实际成本的检查。进一步检查插值前的 125 个端点，发现 1 个反例。TraceLab 可容纳子集 owner g8、k8、c1 的 MSA2 attention 实际为 0.205688，理想为 0.206334 GPU·ms/输出 token，反向差额 0.000647（0.31%）。将实际也限制在相同抽样步后，其值为 0.205697，反例仍在。该理想块使用网格内邻近实测形状换算。[原始端点逐块核查](decode_endpoints.csv) · [完整与可容纳两种输入的逐点结果](blocks.csv)"
    )
    sec.append("## 每执行行的有效工作量")
    sec.append(
        "一次乘加计 2 FLOPs。令 C 为该行在因果掩码下可见的 token 数（含本行），ρ 为实际产生 logits 的行数除以总执行行数。以下按 68 层求和，h=7,168。索引的 Q/K 投影与注意力 Q/KV 共用一次 GEMM，统一归入 GEMM。indexer 的分子计压缩键的 FP4 logits 点积。"
    )
    sec.append(
        table(
            ["块", "每执行行的 FLOPs", "GFLOPs/执行行"],
            [
                ["MoE · 路由专家", "64 × 4 × 6 × h × 5,120", "56.3714"],
                ["MoE · 共享专家", "64 × 6 × h × 5,120", "14.0929"],
                ["MoE · 路由 gate", "64 × 2 × h × 384", "0.3523"],
                ["GEMM · 层 0–3 稠密 FFN", "4 × 6 × h × 18,432", "3.1709"],
                ["GEMM · 融合注意力与索引投影", "68 × 2 × h × (128×256 + 256 + 16×128 + 128)", "34.3146"],
                ["GEMM · 输出投影", "68 × 2 × h × 128 × 192", "23.9579"],
                ["GEMM · LM head", "ρ × 2 × h × 200,064", "2.8681 × ρ"],
                [
                    "MSA2 attention",
                    "68 × 2 × 128 × min(C, 2,048) × (256 + 192)",
                    "0.007798784 × min(C, 2,048)",
                ],
                ["Indexer logits", "68 × 2 × 16 × 128 × C/4", "0.000069632 × C"],
            ],
        )
    )
    sec.append(
        "每个请求、每个 chunk 逐行累加 C，对注意力先截至 2,048 再相加。Prefill 的 LM head 每个已执行 chunk 计末行，verify 计所有验证行。PP8 按原始阶段时间窗和该阶段实际负责的层数计算。Decode 对全部迭代逐请求计数，实际与同批理想共用分子。DSpark 草稿、top-k 选择、通信和等待计入总时间。表中的有效 FLOPs 只计目标模型上述矩阵工作。[逐操作点的 GFLOPs/执行行和 GFLOPs/输出 token](useful_flops.csv)"
    )
    row_values = []
    for stage in ("prefill", "decode"):
        for trace in ("agentx", "v31"):
            for side in ("real", "ideal"):
                group = [
                    r for r in counts if r["stage"] == stage and r["trace"] == trace and r["side"] == side
                ]
                if not group:
                    continue

                def value(cols):
                    vals = [sum(float(r[c + "_GF_per_executed_row"]) for c in cols) for r in group]
                    return (
                        f(min(vals))
                        if abs(max(vals) - min(vals)) < 0.005
                        else f(min(vals)) + "–" + f(max(vals))
                    )

                row_values.append(
                    [
                        stage,
                        name(trace),
                        "实际" if side == "real" else "理想",
                        value(["routed", "shared", "router"]),
                        value(["qkv", "o_proj", "dense_ffn", "lm_head"]),
                        value(["attention"]),
                        value(["index_logits"]),
                        value(["total"]),
                    ]
                )
    sec.append("下表给出各操作点的实算范围，单位为 GFLOPs/执行行。单个操作点的精确值与两个插值端点见 CSV。")
    sec.append(
        table(
            ["阶段", "负载", "设备", "MoE", "GEMM（含 LM head）", "MSA2 attention", "Indexer", "合计"],
            row_values,
        )
    )
    sec.append(
        "令 F 为有效工作量，T 为实际计费的 GPU·s。整柱平均为 F/T/10¹²，彩块为各块 Fᵢ/T/10¹²，面积相加等于总值。块内速率用 Fᵢ/Tᵢ/10¹²，见图中明细。两种速率在 CSV 中都给出相对 **4,500** TFLOPS/GPU 额定密集 FP8 峰值、**4,160** TFLOPS/GPU 紧凑 FP8 MMA 实测值的百分比。路由 MoE 用 FP8 激活和 FP4 权重，按 FP8 Tensor Core 速率定价。不同精度的有效 FLOPs 均按上述固定参考报告百分比。"
    )
    sec.append("## 定价、采样与复核")
    if pre:
        sources = {Path(r["file"]).name: r for r in read(D / "sources.csv")}
        cited = [
            "decomposition_and_tiers.csv",
            "pp4k_cost_and_tiers.csv",
            "ideal_points.csv",
            "points.csv",
            "step_by_batch.csv",
        ]
        sec.append(
            table(
                ["输入表", "采用版本（文件修改时间）", "SHA-256 前 16 位"],
                [[n, sources[n]["mtime"], sources[n]["sha256"][:16]] for n in cited],
            )
        )

    pricing = read(D.parent / "step1/ideal_pricing.csv")
    anchors = {
        int(r["measured_anchor"]) for r in pricing if r["kind"] == "mega_moe" and "anchored" in r["rule"]
    }
    (anchor,) = anchors
    db_path = D.parent / "step1/runtime_pp/profiling/profile_db/mega_moe.db"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        (ms,) = db.execute(
            "select time_ms from mega_moe where gpu_name='NVIDIA B200' and num_tokens=? and ep_size=1 and num_experts=384 and hidden_size=7168 and intermediate_size=5120 and is_outlier=0",
            (anchor,),
        ).fetchone()
    sec.append(
        f"v6 的理想设备将同一工作在一张 B200 上的内核时间除以 N，按 N 张卡计费，本研究 N=8。整模型和前缀常驻 HBM，集合通信、EP dispatch/combine、流水传输、等待、气泡和空闲的理想成本均为零。Prefill 直接采用 Step 1 的 65,536 行预算和闭环两点。网格外推从同配置最大实测行数出发，按计算增量或 HBM 字节定价。EP1 MegaMoE 的大批锚点为 M={anchor:,}、{ms:.6f} ms。Decode 的最大合并步仅为 864 行，采用提交 8eaab6c6 冻结的 55 个 EP1 测点。[Step 1 理想表](../step1/ideal_points.csv) · [外推形状、锚点与公式](../step1/ideal_pricing.csv)"
    )
    audit = read(D / "decode_runs.csv")
    sec.append(
        f"Decode 使用 TP1/EP1 的 simulator timing-predict，全部 384 个专家本地，稠密 GEMM 不切分。每 71 个原始步骤抽取一条，把所有 rank 的请求合并，保留逐请求 KV 长度和验证宽度。按 71 倍样本总时间除以同窗实际输出数。{len(audit)} 个运行端点的纯 decode batch 直方图与 Step 2 完全相符。抽样还原的活动时间相对全量观测最大偏差 {f(max(abs(float(r['busy_sample_error_pct'])) for r in audit), 3)}%，交替抽取一半样本后，理想总成本相对全样本最大偏差 {f(max(float(r['split_half_delta_pct']) for r in audit), 3)}%。实际逐块时间由全窗口无扰动重放取得。真实等待与空闲等于已计费时间减去各 rank 平均有效内核时间。[运行核对](decode_runs.csv) · [Step 2 分批数据](../step2/step_by_batch.csv)"
    )
    sec.append(
        "Decode 在每个后端实际调用处选最近的有效实测网格点（各轴按 log(1+x) 距离，超出行数上界取边缘测点）。设 R=max(F/P, B/8 TB/s)，离格时间取实测时间乘 R目标/R锚。字节数和 FLOPs 取模拟器相同内核的工作量模型，低于最小网格的逐行算子按行数缩放。标记在 slot 内合并，所以标记时间是含估算调用的 slot 总量。Prefill 标出超实测网格的调用，包括扩展 DB 里外推生成的点。常规网格内插值遵循 Step 1。比值在理想为零时留空，另记两者皆零或仅理想为零。正差排名按实际 − 理想降序，abs_gap 为绝对值。[Decode 内核及覆盖](decode_kernels.csv) · [55 个 EP1 实测点](ep1_moe_measured.csv) · [输入版本](sources.csv) · [复现步骤](REPRODUCE.md)"
    )
    (D / "FINAL.md").write_text("\n\n".join(sec) + "\n")


if __name__ == "__main__":
    main()
