# MiniMax-M4 剖析数据来源

被合入的测量均来自 B200。B300 目录只含待执行的形状。SQLite 主键由 GPU、后端和完整参数的规范化哈希构成。每次先用 `launcher kernel-profile merge-db` 合并到临时目录，检查报告后再单独提交数据库。

| 来源 | 数据和版本 |
|---|---|
| 架构 | `m4-arch@b9acce59`，初始数据合并 `1b573cac`，包括 MXFP8 dispatch 的 PyNCCL 测量。 |
| 请求所有者布局 | `m4-parallel@f8947dff`。八卡池 26919，通信 93 个键，GEMM 272 个键。通信使用 `vibesim-profiler-vllm:7fa5e1bfdafe6111`，CUDA 13.0，驱动 620.70.06。FP8 DeepGEMM 使用主机 uv 环境。数据提交 `cf54c74f`、`5fd2db89`、`d8b26ac2`。 |
| 融合 MoE | 八卡池 26919.1。隐藏维 7168，中间维 5120，384 个 routed 专家，top-4，EP8。55 个直方图，冷缓存，每次取八卡最大值，20 次取中位数。数据提交 `d14d486c`。 |
| MoE 镜像 | `localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe`，镜像 ID `9e0881b13be548864327b3c264191b4857160c93dcc266c1f29323ecb929e21a`。DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`，补丁 `57a3a297528792108907f543471491a3041a640f`。运行时采用通用的上投影宽度条件选镜像。 |
| 稀疏注意力 | 两个 registrar 提供各自的工作清单、精度检查和 B200 行。H16 native prefill 存在同一分支上的重测，以祖先版本为基准逐键核对，采用后继提交的 315 行。FA4 H128 的 early-Q 版本见 `357b89fc` 的分支历史。 |
| 集成补测 | 共用单卡池，SLURM 26889，最小 L2 置换 256 MiB。FA4 H16 和 TileLang 注意力使用 `vibesim-profiler-vllm:7985875755474f91`，逐形状检查开头、中间和最后一个 query 的所有 head 与 FP32 参考。草稿 FA4 使用 `vibesim-profiler-vllm:7fa5e1bfdafe6111`，使用原 runner 对采样行的 FP32 检查。状态压缩使用 DeepInfer 的同维度、同压缩率与同状态环大小测试。 |

### 三个重复通信键

架构和并行 lane 对同一组 B200、TP8、H7168、BF16、NVLink 的 `row_all_gather:mnnvl_lamport` 独立计时。选择较晚的并行 lane 测量。其余 90 个通信键都是新增。表中时间单位为 ms。

| 每卡 token 向量 | 先前 | 再测 |
|---|---:|---:|
| [8192, 0, 0, 0, 0, 0, 0, 0] | 1.194299 | 1.168080 |
| [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024] | 0.240073 | 0.215253 |
| 总数 8192，rank 0 有 4096，其余均分 | 0.647632 | 0.619881 |

两侧的时间、带宽、时间戳和 run key 保存在 [逐键审核记录](../../tools/m4/parallel_comm_repeats.json)。合并工具只认可这些已审核的测量对，新出现的独立分歧会停止合并。八卡池和 GEMM 的原始记录见 [并行 lane 来源](../../../wt-m4-parallel/logs/20261204_parallel/fill/PROVENANCE.md)。融合与分解路径的 55 点逐项对照、FP32 精度、4096 回归和交叉编译见 [MegaMoE 实验报告](../../../m4-explore/x-megamoe/FINAL.md)。

在镜像 ID 已核对的本地容器内，三份已安装头文件的 SHA256 均与补丁提交对应的 Git 文件一致。初版清单误用了补丁前的头文件哈希，已更正。用实际宽度 5120 调用环境选择器后，容器内验证成功并返回 DeepInfer 的解释器。见 [镜像检查](wide-image-smoke.log) 和 [三个文件摘要](../../profiling/container/derived_images.json)。

镜像可从仓库内的 [Dockerfile](../../profiling/container/deepinfer_wide_moe/Dockerfile) 和 [DeepGEMM 补丁](../../profiling/container/deepinfer_wide_moe/wide-readiness.patch) 重建。两份文件均为原实验的逐字节副本。八卡实验的冷缓存、正确性和速度比均来自原始镜像。

集成补测还包括 owner g4 的 136 个 FP8 DeepGEMM、204 个 BF16 F.linear、136 个 SiLU-and-mul、16 个字节搬运以及 384 个草稿 FA4 attention 测点。FP8 runner 使用 `vibesim-profiler-default:1d164b041d4e8891`，BF16 GEMM、激活与搬运使用 `vibesim-profiler-vllm:7fa5e1bfdafe6111`。FP8 oracle 在转换比例因子的布局前保存比例，按元素反量化采样行列，并在完整 K 上做 FP32 点积。BF16 使用原始权重和激活做 FP32 点积。搬运核逐字节检查所有输出。激活和草稿 attention 使用已有 FP32 检查。早期仅计时的 GEMM 和搬运行留在临时库，发布的行全部来自执行检查后的测量。[补测 oracle 与冷缓存设置](integrator-oracles.patch)

集成端针对 FA4 warp-exp replay 源码 `9964e792` 重测了全部 315 个 H16 prefill 形状。容器中的 12 份输入文件与该 Git 快照逐字节一致。合并时先将每个旧测量与集成祖先 `76731d19` 核对，再发布新行，数据提交为 `944ee5a3`。[源码摘要](fa4-h16-source.sha256) · [合并报告](merges/fa4-h16-9964e792.json)

融合与分解 MoE 的 [55 点原始对照](mega-moe-comparison.csv) 随分支保存。集成测得的 1,287 个 TileLang 稀疏注意力行覆盖 H16/H128 prefill 和宽度 1、9 的 decode。所有行均按计时与 run key 核对。[逐类核对](integration-measurements.csv) · [并行 lane 与 MegaMoE 的 420 行核对](source-audit.json)

融合 indexer 的 `cooperative_grid` 和 `split_context` 各有 270 个 B200 键，含各 30 个验证点。原始数据提交为 `0ccee48c`，集成数据提交为 `03c37ebb`。模拟器保留分解路径，在相同 decode 形状下比较三种候选。[逐形状实测与精度报告](../../tools/m4-indexer/FINAL.md) · [语义合并报告](merges/m4-indexer-0ccee48c.json)

最终采用 FA4 final-anchor panel8，源码提交为 `5082c403`。H128 的全部 306 行来自 registrar 的 `a6ebe5b1`。集成端重新测量 315 个 H16 点，12 份源码再次逐文件核对。H16 和 H128 的集成数据提交分别为 `b8ac95df` 和 `b9784b55`。两组均以对应的 warp-exp 历史测量为祖先进行核对。[H16 源码摘要](fa4-h16-panel-source.sha256) · [H16 合并](merges/fa4-h16-5082c403.json) · [H128 合并](merges/m4-attn-a6ebe5b1.json)

本次 decode 快照的 H16 Gluon 为 page-mask 源码 `587a389b`（1,503 行，`ec4b5a15`），H128 CuTe 为 `67e3faab`。H128 的宽度 1–3、4–6、7–9 对应 495、504、504 条。集成时从该版本已通过检查的三个原始测量分片折入，数据提交为 `2a3ea189`。对 registrar 随后发布的 `e7167286`，按 B200、后端、头数、宽度逐键复核时长、run key 和异常标记，全部一致。H16 native prefill 的最终快照采用 `01653ec2` 源码与 `52c2faf6` 的 315 条测量。[Registrar 核对](registrar-audit.csv) · [CuTe 宽度 1–3](merges/cute-67e3faab-123.json) · [4–6](merges/cute-67e3faab-456.json) · [7–9](merges/cute-67e3faab-789.json)
