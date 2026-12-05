## 部署、回放与统计口径

每点模拟一个八卡节点，prefill 与 decode 共置。四种布局都使用 EP8 MegaMoE、8,192-token 混合批、DSpark 八个草稿 token，接受概率为 0.811808，含 bonus token 的期望接受长度为 4.5。各布局使用相同的接受随机种子 73。多 owner 使用 vLLM least-loaded 放置。本次研究无法取得 M4 权重、专家路由样本和框架端到端测量，因此专家路由使用均匀分布。owner g4 的草稿 TP4 all-reduce 采用已有 B200 测量的 NCCL。prefill 在 FA4、H16 Gluon 等形状适用的实现间择快。decode indexer 在两个融合实现与分解实现间择快。[模型假设](model/config/minimax_m4.README.md) · [布局预设](presets/minimax_m4/) · [集成测量](logs/20261204_integrate/FINAL.md)

| 布局 | KV GB/GPU | 独立 KV 池 | 每池 token | 节点可缓存的不同 token |
|---|---:|---:|---:|---:|
| TP8 | 44 | 1 | 2,370,176 | 2,370,176 |
| DP8 | 9 | 8 | 484,800 | 3,878,400 |
| DPA-TPW g8 | 44 | 8 | 2,370,176 | 18,961,408 |
| DPA-TPW g4 | 39 | 8 | 2,100,832 | 16,806,656 |

TP8 在八个 rank 上复制单 KV 头和 index cache。DPA-TPW 按请求归属保存一份 KV。g8 和 g4 分别在八卡和四卡组内拆分投影权重，g4 比 g8 多占一部分权重显存。容量列按各预设实际输出的 KV 池计数，每个请求需装入一个池。[逐点 KV 配置](logs/20261204_full_trace/runs/)

**AgentX** 使用工作负载研究指定的 256K 语料，150,000 棵树从第 0 轮开始，26,054,024 轮保留同一顺序及 spawn/join 依赖。用原始会话图恢复了曾逐项截为 300 秒的全部 2,145,122 个等待。前端仅在整树空闲时将最早的下一事件限制为 300 秒，仅在全系统空闲时应用 10 秒上限。c 是同时活跃的会话树数。**TraceLab v3.1** 使用未裁剪的 preserving trace，按记录时刻以 2 倍速到达，c 是活跃会话数上限。DP8 的 9 GB 池只能容纳 484,800 token，但 c10、c25、c50 在三小时内实际进入系统的最长请求分别为 366,622、464,971、310,567 token，因此这三点也保留完整输入。[等待恢复程序](logs/20261204_full_trace/restore_waits.py) · [输入 SHA-256](logs/20261204_full_trace/trace.sha256)

全部模拟运行 180 分钟。按 GLM 长 trace 方法丢弃前 60 分钟，统一报告第 60 至 180 分钟的两小时窗口。原工作负载研究的 v3.1 窗口延伸到第 210 分钟，本次按三小时时长截在第 180 分钟。对每个请求，将已发出的输出 token 均匀分摊到首末 token 之间，再按该区间与统计窗口重叠的时长计数。窗口内的输出总数除以 7,200 秒和 8 卡，即为每卡输出吞吐。TTFT 与 TPOT 按首 token 落在窗口内的请求取分位数。TPOT 是每请求平均 token 间隔，单输出 token 没有 TPOT。命中率是这些请求命中的前缀 token 总数除以完整 prompt token 总数。KV 占用是各池已提交用量之和占容量之和的时间均值，包含可驱逐的前缀。每次迭代记录一次 KV，空闲时段沿用最近一次快照。[GLM 长窗口](../wt-glm53-deploy/artifacts/glm53_playbook/body.html) · [GLM 指标实现](../wt-glm53-colo/logs/20261128_1_glm53_colo/rows.py) · [本次计算](logs/20261204_full_trace/metrics.py)

迭代时间按开始时刻落窗，平均值按迭代数加权。分项百分比则先沿每次迭代的关键路径累加毫秒，再除以窗口内的总迭代毫秒。折叠层保留重复次数，并行段只计关键分支，并列时均分。MoE 包含 gate、专家和 MegaMoE 内部的 EP 通信。Attention 包括目标及草稿 attention、投影和相邻 KV 操作。Indexer 单列。通信计显式 collective 和重排，融合投影/collective 的时间归调用方。其他包括稠密 FFN、输出头及其余草稿计算。表中各项独立四舍五入。[关键路径定义](analyzer/rust/src/breakdown/kernel_time_share.rs) · [分项映射](tools/m4/iteration_breakdown.py)
