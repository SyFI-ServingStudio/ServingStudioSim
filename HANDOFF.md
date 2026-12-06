# MiniMax-M4 必要工作交接

本轮停在独立标签的 CPU 验证。分支 `m4-work` 基于 `minimax-m4@a9a80d5e`，已合入 `m4-parallel@c3da6315`（合并提交 `efddac06`）和 `m4-pp@f7256d2b`（`58430a48`）。本检查点的 SHA 可用 `git log -1 --format=%H -- model/work/models/minimax_m4.py` 读取。本机输出目录 `logs/20261205_0_m4_work/` 也保存含 SHA 的交接副本。

## 已验证

`MiniMaxM4ForCausalLM` 已在 `model/work/registry.py` 注册。推导在 `model/work/models/minimax_m4.py` 的模块文档。新 spec `model/work/attention/msa2.py` 处理共享 K/V、强制选中的当前页和四键压缩。`DenseSwiGLU`、`MoE`、窗口 GQA、Markov 头及 speculative 工作负载使用已有实现。密集 DSpark 的权重种类对照了 Amazon-FMR/Ergo-dspark 的 safetensors 头（revision `dd6ea892381880c614a3b6167efb37ebd6dc781f`）。M4 自身没有 checkpoint；词表、dense FFN 宽度、草稿结构和精度假设沿用研究配置。Q/K 的 RMSNorm 权重假定跨头共享。

| 当前配置及工作负载 | 验证结果 |
| --- | ---: |
| 目标模型总参数 | 2,746,642,876,928 |
| 目标模型每 token 激活参数，仅层内 / 含 embedding 和 head | 66,131,085,824 / 68,999,203,328 |
| 单请求已有 131,072 个 token，verify 9 行，目标 GFLOP/执行行 | 160.141365 |
| 同一批次含 k8 DSpark，按 9 行目标执行行归一 | 171.402760 |
| 同一批次目标权重 / KV 必要字节（独立标签） | 40,990,886,912 / 187,058,208 |
| 同一批次含草稿的权重 / KV 必要字节 | 46,011,321,088 / 858,310,688 |

按 method 的“每执行行的有效工作量”公式代入同一批次得到 160.227217 GFLOP/行。差额 −0.085852 来自三个口径：强制当前页只读该页的因果前缀，索引只打分给完整的四键组，标签另计报告式 (4) 的学习查询点积和加权求和。method 表只含目标模型。预填充 `8192@0` 为 146.478092 GFLOP/行，`256x4096` 单步 decode 为 151.385311；两者的上下文较短。路由权重读取依赖实际触达的专家，按仓库约定交给 Analyzer，以后对账时须单列。

`uv run pytest tests/test_model_work.py -rs` 得到 184 passed、1 skipped（本地缺少 Qwen3.8 快照）。新增两个手算用例，覆盖空前缀 prefill 和 128 Ki 前缀 verify。参数 CLI 及 prefill/decode JSON 均已验证，后两个命令需要 `--gpu B200` 参数选择离线硬件规格，默认 H200 没有 FP4 峰值。结果分别见输出目录的 `params.json`、`prefill.json`、`decode.json` 和 `model-tests.log`。

## 运行状态

`m4-work-build` 已退出。工作树的 `target/release/simulator` 和 `target/release/analyze` 均成功构建，日志为 `logs/20261205_0_m4_work/build.log`。没有在途仿真、GPU 任务或待回收的会话。venv 和 Cargo 产物存放在本机 `/tmp/kanzhu-m4-work/`，不可假定跨主机存在。仅在新工作树中初始化了锁定版 req-frontend。

## 接手顺序

1. **先接通目标模型的精确几何。** 工作目录为 `/raid/kanzhu/ServingStudio/wt-m4-work`，先执行 `source ../.env`。从 `model/work/floors.py::_validate_speculative_totals` 和 `simulator/src/arch/minimax_m4_ep_moe_dspark/target.rs` 入手。区分 k0 的普通请求与 k8 的 speculative geometry；当前 floors 会向二者都索取草稿几何。step2 历史 k0 样本 `tp8_fit_k0_c1` 保留 decode 总长度但 `decode_kv_lens=null`。多请求时不能用平均长度恢复逐页取整。新日志可启用 `logs_decode_kv_lens`；旧日志仅在能从原始记录唯一恢复时使用。统一部署的 k0 入口可对照 method 分支的 `logs/20261204_method/step2/target-only.patch`。
2. **确认 PP 的逐层所有权。** 查看 `simulator/src/arch/minimax_m4_ep_moe_dspark/pp.rs` 和 `analyzer/rust/src/optimality/pipeline.rs`。M4 当前用 `stage_i` 标记子树，Analyzer 读取根标签的阶段序号、总数和层区间。中间阶段的第一层 MoE 还会复用 `layer_0` 注意力位置。先处理这两处，再对八段求和；直接给每段分配一个完整模型会重复计量。
3. **按研究使用的实际 manifest 建图。** 从 `model/work/location_maps/`、`analyzer/rust/src/optimality/location.rs` 和 `wt-m4-method/logs/20261204_method/{step1,step2,ideal64}/` 开始。分别核查 TP、DP、owner g4/g8、EP64、CP g1/g2/g4/g8 以及 PP。区分 k0/k8 的位置集合。注意 TP 的独立/融合投影和索引后端会按工作负载选择；不能把有正工作量的行一律落到未执行的叶子。检查 MegaMoE 的 R5 回填：该 kernel 同时含 routed 和 shared，shared FLOPs 与权重已在独立标签中计入。先核对回填范围，避免重复。
4. **逐图核验。** 从对应的 `presets/minimax_m4/*.yaml` 复制短预设，在本树执行 `uv run python -m launcher <短预设> --dry-run` 后运行。每个部署通过 Analyzer 精确端点 `workers/{pool}/{worker}/iterations/{iter_id}/optimality-kernel-ladder?mode=batch_locked` 核对 mapping ID、R6/R7 和相同几何的 FLOP/字节。原始日志缺失导致无法还原时，明确列出不支持的运行。CPU 仿真滚动并发上限为 8，保留至少 200 GB 空闲内存。
5. **最后执行 `just test-cpu`**，补齐跨上下文、激活专家数和语义映射回归，再将支持矩阵及复跑命令写到 `FINAL.md`、`READY`。当前已验证的 map ID 数为零。根目录现有 `FINAL.md` 来自基线其他工作，不是本轮验收结果。
