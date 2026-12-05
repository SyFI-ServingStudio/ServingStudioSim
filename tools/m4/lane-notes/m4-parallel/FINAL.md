# MiniMax-M4 集成结果

`minimax-m4` 在八张 B200 的参数下完成了 8 次离线 timing-predict，共 26 个迭代。模型来自技术报告的结构重建。约 1.45–1.52 TB 的 routed expert 权重已经超过八张 B200 可用的总 HBM，这些数字用于比较内核和布局。完整模型的部署目标是 B300，目前没有 B300 实测延迟。

四种布局均默认使用 DeepGEMM MegaMoE，`moe_path: ag_rs` 可显式选择分解实现。四种布局均通过该分解路径的完整 B200 预测。[ag_rs 验证](../../../../logs/20261204_integrate/ag_rs_smoke.log)

B200 的 55 个 H7168、I5120、EP8 测点上，融合实现比同形状六段串行总和快 1.12–2.22 倍。两者共用的 gate 在这项内核对照中剔除，在下表的整次迭代中计入。镜像与逐行合并依据见 [数据来源](../../../../logs/20261204_integrate/PROVENANCE.md)。

## 逐次迭代的关键路径

在本组输入上，16 请求普通 decode 最快的是 TP8（15.99 ms），16 请求 verify 最快的是 owner g4（35.21 ms）。单个 owner 追加 2048 token 时，最快的是 TP8（69.30 ms）。

owner g8 的投影和稠密 FFN 使用一个八卡 TP 组，owner g4 使用两个四卡 TP 组。两者均有八个 attention owner，专家并行度均为 8。时间单位为 ms。普通 decode 在 128 Ki-token 上下文中每请求产生一个目标模型行，关闭草稿。verify 在同一上下文中每请求验证 9 行，包含 5 层 DSpark 草稿及其后处理。各布局的第一组请求数是节点总数，均匀分配给 attention owner。prefill 把一个 2048-token chunk 放在第一个 owner，已有前缀为 65,536 token。mixed 在 16 个 verify 请求之外向第一个 owner 追加 512 个 prefill token，前缀同为 65,536 token。最后两组 H128 压力点分别为全节点 32 和 1024 个请求。

| 布局 | 迭代 | 总计 | MoE | Attention | Indexer | 通信 | 其他 |
|---|---|---:|---:|---:|---:|---:|---:|
| tp8 | 普通 decode，16 请求 | 15.99 | 9.59 | 3.00 | 2.15 | 1.04 | 0.21 |
| tp8 | verify，16 请求 | 35.41 | 25.44 | 4.13 | 2.72 | 2.29 | 0.83 |
| tp8 | verify，128 请求 | 64.95 | 31.53 | 14.95 | 10.09 | 6.01 | 2.37 |
| tp8 | prefill，追加 2048 | 69.30 | 33.15 | 20.42 | 9.11 | 4.63 | 1.99 |
| tp8 | mixed，16 verify + 512 prefill | 50.99 | 30.64 | 8.37 | 6.89 | 4.03 | 1.05 |
| dp8 | 普通 decode，16 请求 | 18.34 | 9.59 | 6.44 | 1.46 | 0.00 | 0.85 |
| dp8 | verify，16 请求 | 36.55 | 25.44 | 7.46 | 1.54 | 0.00 | 2.11 |
| dp8 | verify，128 请求 | 48.58 | 31.53 | 11.74 | 2.72 | 0.00 | 2.59 |
| dp8 | prefill，追加 2048 | 147.66 | 62.43 | 70.71 | 9.11 | 0.00 | 5.40 |
| dp8 | mixed，16 verify + 512 prefill | 66.66 | 36.19 | 22.01 | 5.73 | 0.00 | 2.73 |
| dp8 | verify，4 请求/owner | 41.37 | 29.40 | 8.04 | 1.75 | 0.00 | 2.17 |
| dp8 | verify，128 请求/owner | 129.09 | 43.92 | 64.70 | 10.09 | 0.00 | 10.38 |
| owner_g8 | 普通 decode，16 请求 | 16.79 | 9.59 | 3.54 | 1.46 | 1.99 | 0.21 |
| owner_g8 | verify，16 请求 | 35.56 | 25.44 | 4.46 | 1.54 | 3.29 | 0.83 |
| owner_g8 | verify，128 请求 | 54.17 | 31.53 | 9.90 | 2.72 | 7.65 | 2.37 |
| owner_g8 | prefill，追加 2048 | 140.17 | 55.64 | 33.94 | 9.11 | 39.66 | 1.82 |
| owner_g8 | mixed，16 verify + 512 prefill | 68.96 | 36.19 | 12.62 | 5.73 | 13.36 | 1.06 |
| owner_g8 | verify，4 请求/owner | 40.76 | 29.40 | 5.20 | 1.75 | 3.45 | 0.96 |
| owner_g8 | verify，128 请求/owner | 171.79 | 43.74 | 56.94 | 10.09 | 44.49 | 16.54 |
| owner_g4 | 普通 decode，16 请求 | 17.14 | 9.59 | 3.98 | 1.46 | 1.80 | 0.30 |
| owner_g4 | verify，16 请求 | 35.21 | 25.44 | 4.92 | 1.54 | 2.30 | 1.01 |
| owner_g4 | verify，128 请求 | 50.51 | 31.53 | 9.92 | 2.72 | 4.44 | 1.89 |
| owner_g4 | prefill，追加 2048 | 135.61 | 62.43 | 38.87 | 9.11 | 22.94 | 2.26 |
| owner_g4 | mixed，16 verify + 512 prefill | 64.33 | 36.19 | 13.72 | 5.73 | 7.44 | 1.26 |
| owner_g4 | verify，4 请求/owner | 40.24 | 29.40 | 5.52 | 1.75 | 2.54 | 1.04 |
| owner_g4 | verify，128 请求/owner | 147.39 | 43.92 | 55.85 | 10.09 | 25.19 | 12.34 |

分类使用本地 Analyzer 的关键路径，保留 DP 最大值与层重复次数。MoE 包括 gate、routed/shared experts 和融合内核内部的 EP 通信。Attention 包括目标和草稿的注意力、投影、对应的归一化与 KV 操作。Indexer 单列。通信列计独立 collective 和采样重排，融合 GEMM/collective 的整体时间归入调用它的 attention 或 FFN。其他包括 dense FFN、输出头和其余草稿计算。各叶子重新求和与 Analyzer 根节点相差小于 0.005 ms。owner g4 的 DSpark 草稿使用显式选择的 TP4 NCCL all-reduce。四卡 NCCL 的 19 个带宽测点已在库内。运行期间共享八卡池无可用 allocation，默认的 29 个小消息 MNNVL 测点列入缺行清单。 [完整精度 CSV](../../../../logs/20261204_integrate/iterations.csv) · [每次运行的候选集](../../../../logs/20261204_integrate/candidates.json) · [逐迭代实际胜出的稀疏注意力后端](../../../../logs/20261204_integrate/attention-selection.csv)

四种布局的 prefill 均有 5 个候选，decode/verify 均有 5 个候选，按当前形状的预测延迟选择。

两种融合 indexer 的架构网格均有测量，decode/verify 按形状与分解路径比较。两种后端各 270 行。[Indexer 测量](../../../m4-indexer/FINAL.md)

## B200 尚缺的测量

四种布局、目标 decode 与 DSpark、两条 MoE 路径的配置由合并后的 Rust 枚举。下表把默认路径需要的行、仅 `ag_rs` 额外需要的行以及验证宽度 2–8 和额外 workload 形状的测量行分别计数。每个键只计一次。全部 **2549** 个键已逐行写入可直接读取的工作文件，包含精确 GPU、后端、维度、上下文和路由向量。[逐行 JSON](../../../../logs/20261204_integrate/b200/missing) · [按后端统计](../../../../logs/20261204_integrate/b200-by-backend.csv)

| 内核 | 后端 | 默认布局网格 | ag_rs 额外 | 补充验证额外 | 合计 |
|---|---|---:|---:|---:|---:|
| all_reduce_fusion | flashinfer_mnnvl | 29 | 0 | 0 | 29 |
| sparse_shared_kv_mqa_attention | cute_paged_decode | 0 | 0 | 36 | 36 |
| sparse_shared_kv_mqa_attention | gluon_paged_tcgen05 | 0 | 0 | 36 | 36 |
| sparse_shared_kv_mqa_attention | split_decode | 0 | 0 | 36 | 36 |
| sparse_shared_kv_mqa_attention | tilelang | 0 | 0 | 2376 | 2376 |
| sparse_shared_kv_mqa_attention | triton | 0 | 0 | 36 | 36 |
| **总计** | | **29** | **0** | **2520** | **2549** |

B300 共有 **25817** 个待测键，其中默认架构 13572 个、分解 MoE 额外 305 个、补充验证 11940 个。工作文件使用 launcher fill schema v1，按 attention 阶段和 collective 几何拆分，并与 B300 数据库逐键比对。B200 与 B300 的清单均从保存的配置独立再生，并通过逐文件比对。该目录没有 B200 延迟或换算值。[B300 工作文件](../../../../logs/20261204_integrate/b300) · [按后端统计](../../../../logs/20261204_integrate/b300-by-backend.csv)

## 快照与复现

代码/数据快照 `13efd74b`。已合入 `m4-arch@b9acce59`、`m4-indexer@70617299`、`m4-attn@52c2faf6`、`m4-attn-decode@25ac420a`、`m4-parallel@f8947dff`、`m4-workload@a802b764`。H128 CuTe 使用源码 `67e3faab` 的 1,503 行，按对应三个成功测量分片折入，和 registrar 的数据提交 `e7167286` 逐行一致。表中的后端版本均有完整的架构测量网格。后续开发提交可用下述脚本接入。[Registrar 逐组核对](../../../../logs/20261204_integrate/registrar-audit.csv)

`b79b5d4d` 已在历史中。并行 lane 的本地 93 个通信键与 272 个 GEMM 键均已折入。三个重复通信键独立重测后选择了更新值，所有已发布的 `merge-db` 结果均无未解决冲突。后续 lane 提交可在本分支运行 [merge_lanes.sh](../../merge_lanes.sh) 继续合入并重跑构建和 CPU 测试。本次用 `--through m4-attn 52c2faf6 --through m4-attn-decode 25ac420a` 重跑了合并脚本，分支 HEAD 和数据库均保持相同。当前 release 构建和 `just test-cpu` 均通过。Python 通过 6357 项，跳过 39 项。Rust 通过 2008 项，忽略 11 项。[测试日志](../../../../logs/20261204_integrate/gate15.log) · [归因程序](../../iteration_breakdown.py)

[预测配置及精确输入](../../../../logs/20261204_integrate/resolved)对应 [Analyzer 运行目录](../../../../logs/20261204_integrate/timing)。运行使用 `python -m launcher timing-predict --no-gpu --analyzer-essential-only`。若已经登记的可选内核仍有缺行，设置 `VIBESIM_COLLECT_EXPORT` 为工作 JSON 路径可在 CPU 上导出缺口，随后按实有数据建表。可用 `uv run python -m logs.20261204_integrate.regenerate_work --gpu B300 --out /tmp/m4-b300` 从同一快照逐键再生 B300 清单。传入 B200 可再生 B200 缺行清单。[工作文件生成器](../../../../logs/20261204_integrate/regenerate_work.py)
