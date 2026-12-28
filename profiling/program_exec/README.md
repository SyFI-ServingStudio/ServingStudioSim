# program_exec：在 GPU 上执行 Unison 录下的程序

`simulator unison-export` 把编译好的 Unison 程序在一次迭代上写成 JSON（执行 IR）；这里按录制顺序在 GPU 上逐个发射对应的
真实 kernel，并把每个 kernel 的时间和仿真预测对照。TP 部署每个 rank 一份 IR、一个进程、一张卡，all-reduce 真的在它们之间跑。对模型没有任何假设：模型只决定导出什么程序。

```bash
# CPU：建 simulator、导出 IR、检查适配器和 shape。--set 覆盖 case 的 export 参数
uv run python -m profiling.program_exec.launch export profiling/program_exec/cases/glm53_flash.json \
    --output logs/program_exec/l3_mixed --set layer=3 --set requests=512 --set prefill_tokens=4096
# GPU：每个目录依次冒烟 → 计时 → 对照表（Slurm）；一个失败不挡住其他的
sbatch --time=00:10:00 profiling/program_exec/run.sbatch logs/program_exec/l3_mixed [更多目录 ...]
# GPU：按静态地址执行一层，和普通分配逐位比较（在 Slurm 作业里跑）
uv run python -m profiling.program_exec.launch static logs/program_exec/l3 compare moe propagate counterexample
# 哪些 op 有适配器
uv run python -m profiling.program_exec.coverage
```

`export` 参数：`layer` 起始层，`layer_count` 连续几层，`requests` decode 请求数，`context_length` 它们的上下文长度，`prefill_tokens` /
`prefill_prefix` 一个 prefill chunk 的 token 数和已在 cache 里的 token 数，`tp_size` 大于 1 时给作业同样多的卡（`--gres=gpu:N`）。
`mla_layout_copies`、`kda_qkv_copies`、`moe_input_copy`、`router_gate_once` 和 `call_backends`（`调用名=backend`，逗号分隔）要和被测镜像的 vLLM 走同一条路径：这个 case 对应 5629b2614，
它没有那两次拷贝，FlashKDA 之前也不拷贝 q/k/v，也没有 `moe.routed_scale_transpose`（fused MoE 之前的 scale 转置；程序里没有时由 fused MoE 的适配器自己发射），router gate 每层只算一次，KDA prefill 走 FlashKDA；程序里没有 KDA 层时把 `call_backends` 设成空。实测只写到输出目录，不进 profile_db。

## 各文件

| 文件 | 内容 |
|---|---|
| `simulator/src/unison/export.rs` | IR 的格式和导出（文件头注释是格式说明） |
| `ir.py` | 读 IR、解析视图、占位替换、不碰 GPU 的检查 |
| `adapters/` | 每个 (kind, backend)，或复合 op 的一组 kind，一个适配器，复用 `profiling/runners` 的准备和发射代码：`base.py` 接口，`common.py` GEMM、量化、mHC、MoE，`kda.py`，`dsa.py`，`comm.py` all-reduce |
| `executor.py` | 张量绑定和执行：端口每次重来，参数和请求状态跨执行保留，层间的激活按 IR 传 |
| `group.py` | TP 组：同步、交换结果、共用的通信 workspace |
| `static_executor.py`、`static_run.py` | 按 `launcher/memory_layout.py` 排的地址执行，和普通分配逐位比较；见下面"静态地址执行" |
| `measure.py` | 孤立、串行、串行但每段前清 L2 三种计时 |
| `report.py` | 对照表 |
| `coverage.py` | 按源码统计 `simulator/src/unison/op/` 里有适配器的 op 和 kind |
| `cases/*.json` | 一个部署：导出参数、profiler 环境、占位替换表（GLM-5.3-Flash 的已经空了） |
| `CALLING.md` | GLM-5.3-Flash 每个 kernel 怎么调用：import 路径、布局、原地、权重预处理、调优来源 |

## slot 和发射

一个调用有一个或几个 slot（复合 op，例如 `kpool_sparse_mla` = 写 cache + 下标换算 + attention），一个 slot 有一次或几次发射：
Rust 侧 `BuiltOp::launches_slot` 说这一迭代哪些 slot 真的发射，`BuiltOp::slot_launches` 列出每次发射的 Input 和整组重复几遍
（默认一次）。对照表每个 slot 一行；仿真和孤立是各次发射之和 × 重复次数。

## 对照表的列

| 列 | 含义 |
|---|---|
| 仿真 | 仿真对这次迭代的预测（profile_db 插值）。带 `*` 表示 Input 不在网格点上 |
| DB 行 | 实际执行的 kernel 在 profile_db 里同参数的行。没被替换的调用与"仿真"相同；替换掉占位的调用是真实 kernel 的行 |
| 孤立 | 同一进程、同一镜像里跑注册表的 runner：自己的操作数，每次发射前清 L2 |
| 串行 | 整个程序背靠背执行，不清缓存，用 CUPTI 记录按调用切分 |
| 串行+清 L2 | 操作数和串行相同，但每个调用前同步并清 L2 |

状态列：`real` 是 IR 里的真实 kernel，`substituted` 是占位换成的真实操作，`placeholder` 还是占位，`extra` 是 IR 没有的发射（类型
转换、拷贝，以及 runner 按 kernel 名过滤掉的伴随 kernel）。

"孤立 / DB" 是镜像、驱动、测量时间的差别；"串行+清 L2 / 孤立" 是操作数和布局的差别；"串行 / 串行+清 L2" 是缓存状态、
同步和前后 kernel 相邻的差别。这些只说明两列之间变了什么，不等于某个 kernel 差值的原因。

`layer.json` 另有 `serial_synced`（同步但不清 L2）。整层的 `span` 含 kernel 间空隙，host 发射慢于 GPU 时会变大。

## 多个 rank

- `export` 给每个 rank 写 `ir.rank<r>.json`。`dsl::per_rank` 区域里各 rank 的调用不同（EP 时每个 rank 只有自己的专家，rank 0 负载
  最高），其余相同。`ir.validate_group` 在 CPU 上核对各 rank 的 kernel 序列、通信参数和组大小一致。
- 每次捕获前各 rank 用 gloo 同步；逐段捕获时，通信那一段之前再同步一次。背靠背执行里的 all-reduce 时间包含等其他 rank 到达，
  所以各 rank 的 all-reduce 时间不同：最小的那个最接近通信本身。
- 背靠背执行前先用一段占位矩阵乘占住 GPU（时间不计），等 host 把几遍都排进队列再放行；否则 kernel 很短的批次里 GPU 在等 host，
  all-reduce 会把各 rank host 的快慢也算进去。逐段清 L2 / 逐段同步的 all-reduce 列仍含各 rank 发射时刻的差别，不能当通信时间。
- all-reduce 的仿真和孤立列是注册 runner 的口径（MNNVL 是 CUDA graph 回放的平均时间，取最慢的 rank），不是 CUPTI 单次时间。
- 每个 rank 一份 `comparison.rank<r>.*`；`comparison.*` 按层、按通信与否汇总各 rank。

## 静态地址执行

`export` 同时写 `listing.rank0.json`（每个张量的字节和寿命、每个 kernel 的 workspace，编号和 IR 相同）。`launch static` 用它排地址，
分三个区：长期（权重、请求状态、内容要保留的 workspace）、固定（地址不能变、内容可丢）、池（激活和单次发射的 workspace，寿命错开的共用）。
单 rank，导出时用 `--set moe_tile_tokens=N` 给出 fused MoE 的 tile（FlashInfer 自动调优选的，随形状变）。

实测（Slurm 33484，B200，GLM-5.3-Flash 第 3 层 DSA 和第 4 层 KDA，纯 decode 512 / 768 / 1024 行，vLLM 5629b2614，FlashInfer 0.7.3）：
池填 0xFF、填 0x00、每块用完再填 0xFF 三种情况下，最后的 hidden 和请求状态与普通分配 0 字节不同；让一块压住另一块还活着的，比较会失败。

一层的大小（字节；请求状态用 33484 实际建的大小，其余来自清单；池的峰值等于下界）：

| 层 | 行数 | 长期 | 固定 | 池 |
|---|---:|---:|---:|---:|
| 3（DSA） | 512 | 8,744,568,076 | 414,187,520 | 217,272,832 |
| 3 | 768 | 9,351,464,204 | 414,187,520 | 261,035,008 |
| 3 | 1024 | 9,958,360,332 | 414,187,520 | 438,258,176 |
| 4（KDA） | 512 | 9,783,413,260 | 0 | 217,272,832 |
| 4 | 768 | 10,894,903,820 | 0 | 261,035,008 |
| 4 | 1024 | 12,006,394,380 | 0 | 438,258,176 |

### 照这张图写框架代码时要注意

- **标着"每次发射前必须清零"的 workspace**（`--memory`、`--layout` 都会印，JSON 里是 `zero_on_entry`）：稀疏 MLA 的 `multi_cta_counters`。
  它在池里，前一个用它的 kernel 会留下别的内容。其余外面给的 workspace（`fi_sparse_mla`、`vllm_scratch`、`page_table`、`trtllm_moe`）
  填 0xFF 或 0x00 结果相同，不用清。
- **fused MoE 的 workspace 给小了不报错**：512 行时少给 1 MiB，引擎自己又分配了 106,692,608 字节，结果相同。所以要核对大小，
  不能靠报错发现。大小由 tile 定，512 / 768 / 1024 行选中的 tile 是 32 / 32 / 64，需要 189,313,536 / 219,096,064 / 382,339,584 字节，和声明一致。
- **`block_table`** 引擎只有一张，池 cache、MLA cache 和各层共用；清单按批次的请求数算行数，引擎按请求上限（`max_num_reqs`）分配。
  这里的 MLA 适配器另造一张自己的页表，用普通分配，不在三个区里。
- **int64** 在 IR 里借两列 fp32 表示，字节数是对的。
- **`dsa.glue.positions_to_int32`、`dsa.glue.seq_lens_plus_one`** 没有 IR 张量，清单里没有它们的输出（各是每行 4 字节的 int32），执行时跳过，workspace 未知。
  它们读写的是批次元数据（位置、长度），IR 用批次描述，不当张量传；接上就要给读它的 kernel 加操作数。
- 请求状态的大小由引擎定，清单里是未知；执行时按实际建的大小排。

### 只能拷贝到位的输出

引擎函数自己分配输出，没有 `out` 参数，所以跑完再拷到静态地址。要省掉这些拷贝得改引擎：

| 调用 | 引擎函数 |
|---|---|
| `attn_mhc_post_pre`、`ffn_mhc_post_pre`（4 个输出） | `mhc_fused_post_pre_tilelang`；另有一个可以把 `residual` 原地覆盖的版本，其余 3 个输出仍自己分配 |
| `dsa.q_kv_a_norm`（2 段） | `fused_q_kv_rmsnorm` |
| `dsa.indexer.k_norm`、`dsa.indexer.weight_scale` | `_fused_indexer_k_norm`、`_fused_indexer_weight_scale`（`torch.compile` 的函数） |
| `dsa.indexer.q_fwht_quant`（数据和 scale） | `fwht128_quant_fp8` |
| `dsa.indexer.mqa_logits_decode` | DeepGEMM `fp8_fp4_paged_mqa_logits` |
| `dsa.indexer.expand_pools` | `expand_pools_and_append_tail` |
| `kda` 的 gated norm | `rms_norm_gated`：写回输入那块存储，不另分配；IR 把输出记成新张量，所以这里要拷一次 |

其余输出都直接写到静态地址。

### workspace 声明的依据

声明成"没有"的 kernel，三个行数上第二遍起 torch 分配器里超出输出的峰值都是 0，torch 之外的已用显存也没变（驱动按 2 MiB 报，更小的变化看不出来）。
DeepGEMM 的库里没有 CUDA 分配函数的名字，它要显存只能经过 torch。没在这两层跑到的 kernel 保持未知。

只在第一遍出现、不算进声明的：第一次 cuBLAS 矩阵乘在 torch 之外多占 71,303,168 字节，每个进程一次；`dsa.indexer.head_weights`（768 行）和
`dsa.indexer.q_fwht_quant`（512、1024 行）各有一次 2 MiB；`dsa.indexer.k_norm` 在 512 行时第一遍有 53 次小分配，第一次静态执行时峰值
132,644,864 字节，之后都是 0（多半是 `torch.compile` 在编译，没有验证）。

### top-k 的下标次序

`dsa.indexer.topk_decode` 每次跑选出的下标次序不同，每行选中的集合相同。次序会影响结果：普通分配自己跑两遍，稀疏 attention 按不同
次序求和，后面各调用的浮点尾数跟着变（作业 33485，512 行：attention 输出 33,554,432 字节里 676,708 字节不同，层输出 4,194,304 字节里
2,111,243 字节不同）。这是引擎自己的不确定性，和地址怎么排无关。

所以比较静态地址时，这个调用的输出换回第 1 遍的，后面的调用才能逐位比较。`propagate` 阶段不换回，列出差别传到了哪些调用。

## 加一个适配器

写一个 `Adapter` 子类：`shapes(args)` 给出操作数 shape（CPU 上用来和 IR 对），`prepare(torch, args)` 用 runner 的函数造操作数，
`run` 只从 `inputs` 读 IR 绑定的张量。复合 op 设 `slots`，并覆盖 `check_call` / `prepare_call`（能拿到全部 slot 和批次），每个 slot
一段，段名是它的 kind。IR 没有的张量写进 `supplies`，和仿真或 vLLM 不同的地方写进 `notes`。runner 的发射代码还是闭包时，先在 runner
里把它抽成函数或加参数，不要在适配器里重写。

op 在 IR 里还是 elementwise 占位时：录制写明了 `math`（算的公式和常数）的，按 `ir.py` 的 `KERNEL_OF_MATH` 换成真实 kernel；只知道读写多少字节的，在
case 的 `substitutions` 里换（`why` 写出处）；没换的在对照表里标
`placeholder`（GLM-5.3-Flash 剩 `dsa.glue.*`、`dsa.prefill_glue.*` 里算下标的几次小发射，例如 arange、mask 比较、转 int32、加一）。真实操作没有 L1 kind 时适配器设 `registered = False`，孤立列是空的。

## 目前的限制

单 stream、各 rank 批次相同、每请求 1 个 token 的 decode、至多一个 prefill 请求。遇到不支持的程序直接报错。
