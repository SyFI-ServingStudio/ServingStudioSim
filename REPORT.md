# GLM-5.3 DSA top-k 实测 → HiSparse miss 回放（替换 MISS_CURVE）

分支 `glm53-topk`（自 glm53-deploy 058c0c6d），2026-11-28。工具在 `tools/dsa-topk-capture/`（见其 README），
大文件在 `/scratch/kanzhu/glm53-topk/`，仿真在 `logs/20261128_0_glm53_hs_replay/`（软链到 scratch）。

## 结论

1. **旧模型把 k7 decode 的 miss 高估了约 4 倍。** B=49152、w=8 时，旧模型每层每个 request-step 618 个 miss；
   回放（每轮冷启动，按 AgentX 轮长加权）为 **159**，按本数据集自身轮长不加权为 270。
2. **w=8 的 union 远小于假设。** 8 行 top-k 的并集为 4925/层 = **2.40k**（旧模型 4.5k，即 overlap 0.5）；
   等效 overlap **0.80**（w=4：0.74，w=2：0.67）。
3. **宽度 1 时与论文曲线基本一致**（~100k 上下文）：B/k=1/2/4 的 miss 率为 0.32/0.16/0.085，论文为 0.30/0.134/0.067。
4. **可预取占比 = 0.735**：IndexShare follower 层与 leader 选择相同且共享 residency，miss 与 leader 相同、
   leader 算完即知，故占比 ≈ 57/78（各 leader 层 miss 基本相同；0.728–0.743 跨所有配置）。
5. **AgentX HS150 k7 decode 重跑**：HiSparse 暴露拷贝占 step 时间从 7.9–15.6% 降到 2.2–4.5%（exposed 0.5）
   或 1.2–2.4%（follower miss 全部隐藏）；out tok/s/GPU **+6% ~ +16%**，P90 TPS +6% ~ +16%（见下表）。
6. 关键的不确定性已经从"union/曲线"转移到 **每轮 buffer 是否冷启动**以及**轮输出长度**：冷启动时 miss 主要是
   每轮开头的填充（第一个 step ~1660/层，到 ~1000 token 后 ~60/层），所以每 step 的平均值强烈依赖轮长。
   session 级保留 buffer（carry）时 B=49152 w=8 只有 76/层。

## 方法

- **teacher-forced prefill = decode 的选择**（因果注意力下位置 t 的 indexer top-k 只依赖 ≤t 的 token）。
  用 vLLM reference image `vibesim-profiler-vllm:7985875755474f91`（vLLM 5629b26，与 GLM-5.3 NVFP4 corpus 同引擎），
  4×B200 TP4+EP4、fp8 KV、eager、无 prefix cache、一次一个请求。overlay（`hook/sitecustomize.py`，PYTHONPATH 注入，
  不改镜像）包住 `vllm.models.deepseek_v32.attention.sparse_attn_indexer`，在 kernel 写完 `topk_indices_buffer` 后
  读出——即 sparse MLA 随后消费的那份选择——只保存 assistant span（decode 轮）的位置，排序后存 int32。
  两个必须的开关：`sparse_mla_force_mqa`（否则 ≤2048 的 prefill 走 dense MHA，indexer 不写 buffer）和
  `sparse_mla_shard_q=False`（ShardQ 把 indexer query 行分到各 TP rank，rank 0 只有 1/4 的行；第一次跑踩到）。
  84 条全部抓完只用一个 58 分钟 job（job 25973；引擎 227 s，每条 120k 上下文约 7–10 s），358 GB。
- **Indexer 层**：config `index_topk_freq=4, index_skip_topk_offset=3` → 21 个 leader 层（0,1,2,6,10,…,74），
  其余 57 层复用上一个 leader 的 buffer。
- **语料**：nebius/SWE-rebench-openhands-trajectories（OpenHands v0.54 + Qwen3-Coder-480B，真实 issue，含完整工具输出），
  用 GLM-5.3 chat template（tools 进 system、`<tool_call>` XML、`<|observation|>`）渲染、GLM tokenizer 切词。
  60 条自然轨迹（每 repo 取最长，60–123k token）+ 24 条同 repo 两条轨迹首尾拼接（88–228k，第二个 issue 作为新 user 轮）。
  上下文均值 115k、p90 166k、最大 228k（AgentX decode：均值 100k、p90 205k、最大 256k；>228k 的桶由表的末端钳位）。
  每条约 2.7 万个 assistant token，共 2.23M 个 decode 位置。
- **回放**（`replay.py`）：每个请求、每个 leader 层一个 LRU（以 step 为粒度，step 的并集整体 touch，对应 vLLM
  `hisparse_resolve_residency`）；step 宽 w 行、步长 = 每步提交的 token 数（w=8→4，按 AgentX trace 的 DFlash2
  逐位接受率算出期望 3.52 tok/step；w=4→3，w=2→2，w=1→1）；step 自己的行（≥t）不 miss；ctx ≤ B 走无 miss 快路径
  （与仿真一致）。轮开始：cold（空 buffer，vLLM 新请求得到新的 hot state——读代码推断，未实测）、warm（预装最近 B 个位置）、
  carry（沿用上一轮结束时的 buffer）。B=16k/24k/49k/96k，另有论文点 2k/4k/8k（w=1）。
- **轮长重加权**（`miss_table.py`）：冷启动下 miss 与"本轮已解码多少"强相关，而数据集轮长（均值 235 token）远短于
  AgentX（均值 863，按 step 加权更长）。表值 = Σ_n m(ctx 桶, 轮内偏移桶 n)·H(ctx 桶, n) / ΣH，H 为 AgentX trace
  在该格里的 request-step 数；数据不足的格用同偏移桶的全上下文均值，超过最长轮的偏移用最后一个桶（轮内稳态）。

## 验证

- **IndexShare 复用**：每个 shared 层开始时的 buffer 与其 leader 写出的完全一致（1,373,415/1,373,415 行），
  leader 自己 attention 之后 buffer 也未被改写（505,995/505,995）。
- **decode vs teacher-forced prefill**（n000 前 12k token，贪心解码 48 个 token，再把这 48 个 token 一次 prefill）：
  逐行并非逐位相同——与 decode 的 top-k 重合度 layer 0 为 0.9998，越深越低（layer 42–54 约 0.72–0.75），
  原因是 1 行 decode batch 与 12k 行 prefill 的 bf16/fp4 数值差在 top-k 边界上翻转。但 buffer 关心的统计量一致：
  相邻位置选择重合度 decode 0.729 vs prefill 0.733，8 行并集/k 1.886 vs 1.870（`validate_locality.py`）。
  因此回放的 miss 统计可信，单个位置的集合不可逐一对应。

## 结果

### 宽度 1 与论文（~100k 上下文带，miss / 2048）

| B | B/k | 论文 | 回放 cold | 回放 carry |
|---|---|---|---|---|
| 2048 | 1 | 0.300 | 0.324 | 0.322 |
| 4096 | 2 | 0.134 | 0.160 | 0.157 |
| 8192 | 4 | 0.067 | 0.085 | 0.079 |

### w 行并集（B=49152，AgentX 加权）

| w | 并集/层 | 并集/k | 等效 overlap | 旧模型并集 |
|---|---|---|---|---|
| 2 | 2729 | 1.33 | 0.67 | 3072 |
| 4 | 3653 | 1.78 | 0.74 | 5120 |
| 8 | 4925 | 2.40 | 0.80 | 9216 |

### 每层每 request-step 的 miss（ctx > B 的 AgentX step 加权；括号内为未重加权）

| B | w | 旧模型 | cold | warm | carry |
|---|---|---|---|---|---|
| 16384 | 1 | 137 | 92 (104) | 86 | 83 |
| 16384 | 8 | 1416 | 360 (409) | 335 | 323 |
| 24576 | 8 | 926 | 254 (324) | 215 | 200 |
| 49152 | 1 | 137 | 41 (68) | 25 | 20 |
| 49152 | 4 | 343 | 121 (203) | 73 | 58 |
| 49152 | 8 | 618 | **159** (270) | 96 | 76 |
| 98304 | 8 | 618 | 132 (266) | 39 | 25 |

敏感性（B=49152 w=8 cold）：不考虑接受率、步长 8 时为 315（每轮填充摊到一半的 step 上）；当前轮内最近 256 个
token 视为常驻：158（几乎无影响）。自然 vs 拼接轨迹（未加权）：243 vs 272。可预取占比在所有配置 0.728–0.743。

B=49152 w=8 cold 按上下文（每桶 16k）：

| ctx (k) | 回放 step | 未加权 | 加权 | 可预取 | AgentX step 覆盖 |
|---|---|---|---|---|---|
| 57 | 98596 | 221 | 146 | 0.734 | 0.94 |
| 90 | 62010 | 275 | 162 | 0.736 | 0.87 |
| 122 | 25905 | 293 | 154 | 0.734 | 0.86 |
| 155 | 15688 | 303 | 161 | 0.734 | 0.65 |
| 188 | 7293 | 249 | 209 | 0.738 | 0.96 |
| 221 | 1217 | 319 | 162 | 0.736 | 0.55 |

轮内偏移（token）的 miss/层/step（全上下文）：0–16: 1660，16–32: 520，32–64: 348，64–128: 268，128–256: 181，
256–512: 113，512–1k: 72，1–2k: 57，2–4k: 78，4–8k: 118（后两桶样本少）。

### AgentX HS150 k7 decode 重跑（EP8 ladder_mega，B=49152，150 GB/GPU host，窗口为后 2/3 小时）

`old` 与 wt-glm53-deploy `logs/20261128_12_glm53_decode_agentx150` 的 k7/ladder_mega 逐字段相同（summary.json 无数值差异）。

| conc | 指标 | old | replay cold, exposed 0.5 | replay cold, follower 全隐藏 | replay carry, follower 全隐藏 |
|---|---|---|---|---|---|
| 64 | out tok/s/GPU | 1011 | 1073 (+6.1%) | 1084 (+7.2%) | 1090 (+7.8%) |
| 64 | P90 TPS | 114.5 | 121.5 | 122.8 | 123.5 |
| 128 | out tok/s/GPU | 1711 | 1889 (+10.4%) | 1923 (+12.4%) | 1941 (+13.4%) |
| 128 | P90 TPS | 97.1 | 107.1 | 109.0 | 110.0 |
| 192 | out tok/s/GPU | 2065 | 2323 (+12.5%) | 2372 (+14.9%) | 2399 (+16.2%) |
| 192 | P90 TPS | 78.3 | 88.2 | 90.0 | 91.1 |
| 256 | out tok/s/GPU | 2131 | 2410 (+13.1%) | 2462 (+15.5%) | 2483 (+16.5%) |
| 256 | P90 TPS | 70.6 | 79.8 | 81.6 | 82.7 |
| 64/128/192/256 | 暴露拷贝占 step 时间 | 7.9/12.8/15.0/15.6% | 2.2/3.7/4.4/4.5% | 1.2/2.0/2.4/2.4% | 0.6/1.1/1.2/1.2% |

（P90 TPS = 1000 / 请求平均 TPOT 的 p90，与 deploy 的 decode_curve.py 相同；replay_carry_e05 见 `compare.json`。）
建议默认采用 "replay cold, exposed 0.5"（`decode_replay_cold_e05.yaml`）作为保守值；follower 全隐藏要求 3 层计算
时间盖住 follower 的拷贝，这一点未验证。

## 仿真集成

- `simulator/src/arch/hisparse.rs`：新 `MissTable`（JSON；轴为 widths × ctx_points × buffers，值为每层每 request-step
  的 miss 与可预取占比；上下文、宽度分段线性插值并钳位；ctx ≤ B 仍为 0）。`HisparseConfig` 新增 `miss_table`、
  `prefetch_hidden`；未设置时走原解析曲线，运算顺序保持不变（old 重跑逐字段相同）。
- 新 arch 参数（`glm52_vllm_nvfp4_dp_attn_dsa_moe`、`glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2`）：
  `hisparse_miss_table: model/hisparse/glm53_swe_rebench_lru_{cold,carry}.json`，
  `hisparse_prefetch_hidden: h`（设置后每个请求的暴露比例 = 1 − h·可预取，替代 `hisparse_exposed_io_fraction`）。
  表必须含所配 buffer 且 top_k 相同，否则构建报错。
- 单元测试 4 个（插值/钳位、rank_step 暴露比例、配置校验、随仓库发布的表可加载）；`just test-cpu` 全绿；
  `just test-presets` 有 2 个失败，与本改动无关（DeepSeek-V4.1 deepinfer 成员缺 mega_moe profile 行，glm53-deploy 上同样失败）。
- 表只覆盖 B ∈ {16384, 24576, 49152, 98304}、w ∈ {1, 2, 4, 8}（步长 1/2/3/4，对应 AgentX DFlash2 接受率）；
  换 drafter/接受率或轮长分布差别大的 workload，应以该 trace 重跑 `miss_table.py --trace`（CPU，约 1 分钟）。

## 局限

- 轨迹由 Qwen3-Coder 生成，不含 GLM-5.3 的 thinking；decode 轮的内容是工具调用为主的短文本。
  轮长差异已通过重加权处理，但长 thinking 段的选择局部性没有被测到（轮内稳态 miss 只来自 >1k token 的少数长轮）。
- 拼接轨迹用于 150–228k；>228k 由表钳位。
- 验证只做了一个 12k 前缀、48 个 token；更长上下文下 decode/prefill 统计一致性是外推。
- verify 的被拒草稿行用真实 token 近似（与任务说明一致）。
- "每轮冷启动"来自阅读 vLLM HiSparse 代码（新请求获得新的 hot state），未在真实 HiSparse 运行中测量；
  GPU 驻留的最近页（vLLM resident pages）未计入，敏感性显示"最近 256 token 常驻"影响 <1%。

## 复现

```bash
# 1. 语料（CPU，镜像内）：见 tools/dsa-topk-capture/README.md（prep_transcripts.py）
# 2. 抓取（4×B200，58 min）
sbatch --partition=main --time=00:58:00 tools/dsa-topk-capture/run_capture.sbatch all captures --deadline-s 2900 --val-transcript n000
# 3. 验证 / 回放 / 表 / 数字
python tools/dsa-topk-capture/validate_report.py; python tools/dsa-topk-capture/validate_locality.py
python tools/dsa-topk-capture/replay.py --jobs 170          # ~20 min
python tools/dsa-topk-capture/miss_table.py --init cold --trace logs/20261128_0_glm53_hs_replay/traces/agentx_decode_k7.csv \
  --table model/hisparse/glm53_swe_rebench_lru_cold.json --summary /scratch/kanzhu/glm53-topk/analysis/summary_cold.json
PYTHONPATH=tools/dsa-topk-capture python tools/dsa-topk-capture/report_numbers.py
# 4. 仿真
uv run python -m launcher logs/20261128_0_glm53_hs_replay/decode_replay_cold_e05.yaml --no-analyze
uv run python logs/20261128_0_glm53_hs_replay/compare.py; uv run python logs/20261128_0_glm53_hs_replay/io_share.py
```
（tools 下脚本用带 numpy 的 `ServingStudioSim/.venv/bin/python` 运行。）
