# GLM-5.3-Flash 用到的 kernel：怎么调用

Unison 的 IR 说清算什么；这里只写它不管的调用细节：import 路径、参数布局、是否接受不连续的输入、是否原地、权重怎么预处理、调优结果从哪来。

- 源码出处都相对 5629b2614 的 `vllm/`，写成 `文件:行`。`实测` 指同一镜像的对照：第 4 层的写法和参考引擎逐位相同（Slurm 33166、33261），
  第 3 层是引擎真实调用的参数形状和 stride（33261，`logs/l4/33261.ref3.log`）。没有出处的写“未验证”。
- 引擎每 token 张量都是 [rows, …]，行序是 decode 在前、prefill 在后（`models/glm5next/nvidia/sparse_indexer.py:244`）。
- 张量的 shape、公式、常数和次序看 IR：`calls` 按引擎发射的次序排，`math` 是公式，`note` 是公式之外容易写错的地方。IR 的 dtype 没有整数，下标张量（int32、int64）都记成 fp32。
- 自己搭进程时，decode 的 top-k 之前要先调 `vllm.v1.worker.workspace.init_workspace_manager(device)`（引擎在 `v1/worker/gpu_worker.py:583` 调），否则取不到工作区。
- “调优”：FlashInfer 的 kernel 用引擎启动时调优的结果（见 fused MoE 一节）；`@triton.autotune` 的 kernel 在进程里第一次遇到新形状时自己选；其余没有调优。

## 两种 KDA 层和 DSA 层都用的

### mHC（`mhc_fused_post_pre_rms_norm`）
- `vllm.model_executor.kernels.mhc.tilelang.mhc_fused_post_pre_tilelang`（`:980`）。
- x [rows, 4096] bf16，residual [rows, 4, 4096] bf16，post [rows, 4, 1]、comb [rows, 4, 4] fp32；返回（residual, post, comb, 归一化后的子层输入）。
- 不写输入（docstring “Never writes to its inputs”）；会原地写 residual 的是 `…_reuse_residual`，GLM 不用它，IR 也把新的残差流记成新张量。
- fn 转 fp32，scale、base 是 fp32（`models/glm5next/common/model.py:561-572`）；norm 权重 bf16。`n_splits=1, tile_n=1`（同文件 `:788`），kernel 自己按形状选，不看这两个值。
- 是否接受不连续输入：未验证。

### bf16 linear（`torch_linear_vllm`）
- `torch.nn.functional.linear(x, weight)`，无 bias。输入可以是 in_proj 输出里的一段（f_a、g_a，stride 24896；实测）。权重不处理。

### FP8 linear（激活量化 + DeepGEMM）
- **只有共享专家和 dense FFN 这样跑**。DSA 的 fused_qkv_a、q_b、kv_b、o_proj 在 checkpoint 里也是 FP8，但引擎加载时乘 scale 还原成 bf16，走上一节的 bf16 linear（IR 里这些参数 dtype 是 bf16、checkpoint_dtype 是 fp8_e4m3）。
- 量化：`vllm.model_executor.layers.quantization.utils.fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)`（`:766`）。每行内要连续（`x.stride(-1) == 1`）。
  scale 是 int32 [rows, ceil(组数/4)]，4 个 UE8M0 一个 int32，stride (1, rows 补到 4 的倍数)。
- GEMM：`vllm.utils.deep_gemm.fp8_gemm_nt((x, x_scale), (w, w_scale), out)`（`:600`；引擎的调用在 `model_executor/kernels/linear/scaled_mm/deep_gemm.py:137`）；out bf16，调用者分配。
- 权重：checkpoint 的 `weight_scale_inv` 是**乘**上去的 scale，且不是 2 的整数次幂。先 `w.float() * scale` 还原，再 `per_block_cast_to_fp8(…, [128, 128], use_ue8m0=True)` 重新量化
  （从 `vllm.utils.deep_gemm` import，`:1099`；引擎的调用在 `fp8_utils.py:1096-1154`），scale 经 `transform_sf_into_required_layout` 打包（`:1169`）。gate‖up、q_a‖kv_a 先拼再处理（实测，共享专家）。

## KDA 层

### 短卷积，有 prefill 时（`gdn_causal_conv_prefill`）
- `vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_fn`（`:513`），引擎的调用在 `models/glm5next/common/kda.py:632`。
- x 是转置后的 [24576, rows]，直接传 in_proj 输出的一段，stride (1, 24896)（实测；`validate_data` 默认 False，为 True 时也只要求某一维 stride 是 1）。
- 权重 fp32 [24576, 4]（checkpoint 是 bf16；用 bf16 约三分之一的输出差最后一位，实测）。`compute_causal_conv1d_metadata`（`v1/attention/backends/utils.py:1203`）给 `metadata`。
- 输出是新张量；状态池按 `cache_indices` 原地更新，`has_initial_state=False` 的序列当作全零。

### 短卷积，纯 decode（`gdn_causal_conv_decode`）
- 同文件 `causal_conv1d_update`（`:1120`）。x [rows, 24576]，stride (24896, 1)（实测）；**结果写回 x**，状态池原地更新。权重同上。

### `gather_initial_states` / `scatter_states`
- `vllm.model_executor.layers.mamba.ops.{gather_initial_states:45, scatter_states:73}`。
- `gather(state, indices, has_initial_state)` 返回新的稠密张量，新请求的行是零；`scatter(state, src, indices)` 原地写 state。indices 是 int32 或 int64；每个 slot 内要连续，行之间不必。

### chunk prefill（`flashkda`）
- `import vllm._flashkda_C` 后调 `torch.ops._flashkda_C.fwd(q, k, v, g, beta, head_dim**-0.5, out, workspace, A_log, dt_bias, lower_bound, initial_state, final_state, cu_seqlens, None, None)`
  （`models/glm5next/common/kda.py:400-450`）。最后两个是前缀 checkpoint，不用时 None。
- q、k、v [1, rows, 64, 128] bf16 **接受按行不连续**：引擎直接传卷积输出里的三段，注释写明 “passed without a copy”；去掉拷贝后逐位相同（实测）。g、initial_state、cu_seqlens 引擎调了 `.contiguous()`，它们本来就连续，不多发 kernel。
- beta 是没过 sigmoid 的 bf16 logits；A_log [64]、dt_bias [64, 128] fp32；out、final_state 由调用者分配；workspace 大小用 `torch.ops._flashkda_C.get_workspace_size(rows, heads, sequences)`。
- 拷不拷贝由引擎版本定：GLM 从 `b443c1cc4e`（2026-09-14，第一个有 FlashKDA 的版本）起先对 q、k、v 各调 `.contiguous()`，`602811546b`（2026-10-31）去掉；
  `3f667d7eb` 的 GLM 没有 FlashKDA 这条路。runner 用 `strided_qkv` 区分：有这个键的行不拷贝，没有的行含三次真拷贝；部署选项是 `kda_qkv_copies`，默认不拷贝。
- Triton 那条路是 `chunk_kda_with_fused_gate`，要先对 beta 做一次 sigmoid（同文件 `:742`）；GLM-5.3-Flash 在这个版本用哪条由 `kda_prefill_backend` 定。
- 和 `kda_chunk_prefill_vllm_triton.py:141-149` 报错文字的差别：它说长度 1 的序列一律是 decode，到不了 prefill。引擎里只有**有旧状态**的长度 1 序列才是 decode；新请求只有一个 token 时算 prefill，好屏蔽
  slot 里的旧状态（`v1/attention/backends/gdn_attn.py:376-398`）。Unison 的 `one_token_prompt` 和引擎一致，报错文字不对。

### 递推 decode（`kda_recurrent_decode`）
- `vllm.models.glm5next.nvidia.ops.third_party.kda.fused_recurrent_kda`（`kernels.py:148`）。
- q、k、v [1, rows, 64, 128]、beta [1, rows, 64] 按 token stride 直接读，不用拷贝（`:127-130, 177`）。`sigmoid_beta=True, compute_gate=True`，A_log 和 dt_bias 由函数自己拉平。
- 状态池按 `ssm_state_indices` 原地更新；out 可由调用者给，要连续（`:81`）。`@triton.autotune`。

### 输出 norm（`gdn_gated_rms_norm`）
- `vllm.third_party.flash_linear_attention.ops.kda.rms_norm_gated(x, g, weight, None, "sigmoid", eps=1e-5)`（`:407`）。
- g 传 [rows, 64, 128]：函数从倒数第二维取头数。128 宽时 g 可以按行不连续；x 不连续会被它自己拷贝（`:421-427`）。返回新张量。

## MoE

### gate（`gemm_fp32_output`）
- 不超过 16 行：`vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm(x, weight)`（`:340`），两者都是 bf16，返回 fp32 [rows, 288]。
- 更多行：`torch.mm(x, weight.T, out_dtype=torch.float32)`（`model_executor/layers/fused_moe/router/gate_linear.py:382`）。两条路的 logits 差约 1.3e-6（实测）。权重不处理。

### SwiGLU（`clamped_swiglu`）
- `vllm.model_executor.layers.fused_moe.utils.swiglu_limit_func(out, gate_up, 10.0)`（`:819`），底下是 `torch.ops._C.silu_and_mul_with_clamp`。前一半是 gate；写进调用者给的 out。

### routed 的激活量化
- `fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=True)`（`:632`），eps 1e-10，scale 是 fp32。返回的 scale 逻辑形状 [rows, 32]，stride (1, rows)，它的转置 [32, rows] 是连续的，
  正是下一个 kernel 要的，不另发转置（`model_executor/layers/fused_moe/oracle/fp8.py:806-810`；实测 `[32, 4608] stride [4608, 1]`）。

### fused MoE（`flashinfer_trtllm`）
- `flashinfer.fused_moe.trtllm_fp8_block_scale_moe`（调用在 `model_executor/layers/fused_moe/experts/trtllm_fp8_moe.py:535`）。先 `import vllm.model_executor.layers.fused_moe`，否则循环导入（实测）。
- hidden_states FP8 [rows, 4096]，hidden_states_scale fp32 [32, rows]，routing_logits fp32 [rows, 288]。返回新张量。
- 专家权重：gate‖up 换成 up‖gate（`flashinfer_utils.swap_w13_to_w31`，scale 同样换），再 `_shuffle_deepseek_fp8_moe_weights`（`:470`）排成 BlockMajorK，
  形状 [288, 32, 4096, 128] 和 [288, 16, 4096, 128]。scale 是 checkpoint 的 fp32 原值 `clamp(min=1e-10)`（`:656-666`），**不**重新量化。
- `routing_method_type=2, weight_layout=2, fp8_quantization_type=1, use_shuffled_weight=True, tune_max_num_tokens=8192`，`gemm1_clamp_limit` 是每专家一个的 fp32 张量（实测）。
- 调优：引擎启动时 `model_executor/warmup/kernel_warmup.py:585` 跑 `flashinfer_autotune`。单卡用 FlashInfer 自己管理的缓存（`autotune_v2`）；多 rank、PP 或多节点用
  `flashinfer_autotune_root()/<配置哈希>/autotune_configs_dp<d>_rank<r>.json`（`flashinfer_autotune_cache.py:40-110`）。复用引擎结果：`flashinfer.autotune_cache.autotune_v2(mode="replay")`。
  `autotune_v2` 默认挂到**整个进程**，不只管 MoE：不套引擎的缓存时，decode 512 行整层 1891 µs，套上是 1461 µs，差在 fused MoE 的两个 GEMM 换了 kernel（实测）。
  行数超出调优过的桶时（例如 4608 行）回落到默认 tactic（-1），引擎也一样。
  L1 runner 用自己的缓存（`profiling/runners/autotune_cache.py`），选出的 GEMM 可以不同：混合 4608 行时整层差约 2%，数值不变（实测）。

### 共享专家的 stream
- 不超过 256 行（`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`）时在旁路 stream 上，先于 gate 发射（`model_executor/layers/fused_moe/runner/moe_runner.py` 的 `_forward_impl`；实测 128 行）；
  更多行时在主 stream 上：gate、共享专家、routed（实测）。

## DSA 层

### q、kv 的 RMSNorm
- `vllm.models.common.ops.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps)`（`fused_qk_rmsnorm.py:195`）。q [rows, 1536]、kv [rows, 512] 是同一个输出的两段，stride 2048；每行内要连续，权重要连续。返回两个新张量。

### 吸收（`q_absorb`、`v_up`）
- `torch.bmm(q.transpose(0, 1), W_UK_T, out=…)` 和 `torch.bmm(x, W_UV, out=out.transpose(0, 1))`，都直接写进 [rows, heads, …] 的转置视图（`model_executor/layers/attention/mla_attention.py:1154, 1514`）。
- `kv_b_proj` bf16 [heads·512, 512]（每头 256 个 key 加 256 个 value；`qk_nope_head_dim` 是 256，不是 512）转置后按头拆成 W_UK、W_UV，再排成 W_UK_T [64, 256, 512]、W_UV [64, 512, 256]（`:409-425, 1424-1426`）。
- q 量化成 FP8 用固定 scale 1.0，在 `_DecodeConcatQuantFP8` 里（`:1155-1161`）。

### 整层的次序（IR 里也是这个次序）
- 混合批次先选 prefill 行、再选 decode 行：打分、top-k、转 int64、展开、写缓冲各发射一次；两次展开合起来才是整批。
- latent KV 在 q 吸收**之前**写进 MLA cache，一次写完 decode 和 prefill 行。
- 分块的起点不在池边界上时，跨过起点的池不写也不补（`sparse_indexer.py` 的 docstring “Assumes pool-aligned chunk starts”）；prefill 行少于 4 时整段写池都不发射。
- 只有 1 个 token 的新请求在 DSA 里算 decode 行，在 KDA 里算 prefill 行。

### indexer 的三个小 kernel
- `vllm.models.glm5next.common.attention` 的 `_fused_indexer_k_norm`（`:55`）、`_fused_indexer_weight_scale`（`:63`），都是 `torch.compile`，第一次调用要编译；返回新张量。k 是 [rows, 160] 输出里的一段，stride 160（实测）。
  - `_fused_indexer_k_norm(x, weight, bias, 128, 1e-6)`：weight、bias 是 fp32 的 `torch.nn.Parameter`。传普通张量时 inductor 生成循环 reduction（`triton_red_*`），引擎的是 persistent reduction（`triton_per_*`），末位不同（实测）。
    persistent 的 XBLOCK 由自动调优从 1、8、32 里选，引擎的结果等价于 XBLOCK=1；选到 8 或 32 时不超过 0.006% 的元素差末位，最大差 0.0156（实测）。第一次以很少的行（2 行）编译时只有 XBLOCK=1 一个候选。
  - `_fused_indexer_weight_scale(weights, q_scale, scale)`：weights [rows, 32]，q_scale 是 **[rows, 32, 1]**（多一维），scale = 128^-0.5 · 32^-0.5 = 0.015625；三者 fp32。
- `head_weights` 是 `torch.mm(hidden.float(), wp_fp32)`：hidden 和权重都先转 fp32，防止 bf16 误差改变接近的排名（`:298-306, 316-318`）。
- `vllm.models.glm5next.nvidia.ops.kpool_compress.fwht128_quant_fp8(q)`（`:110`）：q 要 view 成连续的 [rows·32, 128] bf16；返回 FP8 和 fp32 scale [rows·32, 1]。

### kpool 的四个状态 kernel（同一文件）
- cache：uint8 [页, 每页 32 个池, 132]（实测）。132 只是每池的总字节数，**页内不是一池一池交错的**：先放全部 key（每池 128 字节 FP8），再放全部 scale（每池 4 字节，同一个 UE8M0 重复四次）。
  IR 的 `math.pools_per_page` 是计价用的页大小，不是这个数。tail：bf16 [块, 2, ring, 128]，第 0 半是 key、第 1 半是 gate score。ape（位置 bias）[4, 128] fp32，checkpoint 是 bf16。
- `kpool_compress_and_write_cache`（`:269`）：输入是先 gather 出来的 [n, 4, 128]（`sparse_indexer.py:97-112`，每个 token 一行，不完整的靠 `write_mask` 跳过），原地写 cache。
  `(cache, slot_k, slot_score, ape, loc, pool_size=4, head_dim=128, write_mask=…, round_scale=True)`：key 的形参叫 `slot_k`，`loc` 是 int64 的扁平下标（不结束一池的行是 -1，由 `write_mask` 挡掉）。不连续的输入它自己拷贝（`:310-319`）。
- `kpool_seed_tail_cache(tail, key, gate_score, tslot, kpool, head_dim=128)`（`:435`）：原地写 tail；第 5 个参数是池大小 4，必填；tslot 是 int32；`tail.stride(3)==1`、`stride(2)==128`。
- `kpool_decode_update_and_maybe_write_cache_batched`（`:646`）：key、score [请求, 1, 128]，原地写 tail，凑满一个 pool 时也写 cache。
- `expand_pools_and_append_tail(pool_ids, seq_lens, 4)`（`:904`）：pool_ids 是 int64 [rows, 512]，返回 int32 [rows, 2051]。混合批次里 prefill 和 decode 各调一次（实测）。

### prefill 的打分和选择
- `vllm._custom_ops.cp_gather_indexer_k_quant_cache(cache, dst_k, dst_scale, block_table, cu_seq_lens)`（`_custom_ops.py:3592`）：先把这些请求的 pool 拷成连续的一段，写进调用者给的张量。IR 里是 `dsa.prefill_glue.pool_key_gather`。
- `vllm.utils.deep_gemm.fp8_fp4_mqa_logits((q, q_scale), (k, k_scale), weights, ks, ke, max_seqlen_k)`（`:703`）：q FP8 [rows, 32, 128]，k [pool 数, 128]，两个 scale 都是 int32 的 UE8M0，
  由 `mqa_logits_mx_inputs` 从 fp32 换出来。第 i 行只看 [ks[i], ke[i])；输出超出部分没有清理。
- `torch.ops._C.top_k_per_row_prefill(logits, starts, ends, out, rows, stride0, stride1, k)`（`sparse_indexer.py:445`）：写进 int32 的 out。
- 选出的下标**每次运行次序可以不同**；同一批次重跑 attention 输出会差末位，把 pool_ids 换回第一遍的就全部逐位相同（实测）。

### decode 的打分和选择
- `vllm.utils.deep_gemm.fp8_fp4_paged_mqa_logits(…, indices=)`（`:807`）：直接读分页的 cache [页, 每页 pool 数, 1, 132]；q [rows, 1, 32, 128]；context_lens、block_tables 是 int32，block_tables 最后一维 stride 要是 1；
  schedule_metadata 来自 `get_paged_mqa_logits_metadata`；输出宽度是 `max_model_len // 4`。
- `vllm.model_executor.layers.indexer_topk.get_indexer_topk(backend)(logits, lens, next_n, out, k, max_seq_len)`（`:137`）。`max_seq_len` 按 **token** 数给（最长位置 + 1），不是池数。backend 默认 `auto`：不超过 64 行用 cooperative，再多用 persistent（`:21, 264-285`）。次序同样不保证。

### MLA cache 和稀疏 attention
- cache 是 uint8 [页, 8576, 512]，stride [4866048, 512, 1]：页与页之间不连续，不能 view 成 [页·8576, 512]（实测，只看过一次单卡部署；别的部署页大小是否相同未验证）。读的时候 `.view(torch.float8_e4m3fn)`。
- 写 cache：`vllm._custom_ops.concat_and_cache_mla(kv_c, k_pe, cache, slot_mapping, "fp8", scale, skip_scale=True)`（`:3252`），原地写；k_pe 是宽 0 的张量。引擎在 q 吸收之前写。
- 下标换算：`vllm.v1.attention.backends.mla.sparse_utils.triton_convert_req_index_to_global_index(…, return_valid_counts=True)`（`:493`），-1 表示空位；同时给每行有效个数。
- `flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla`（调用在 `v1/attention/backends/mla/flashinfer_mla_sparse.py:660`）：query [rows, 1, 64, 512] 和 cache 必须同 dtype（FP8）；block_tables [rows, 1, 2176]；
  `sparse_mla_top_k` 传表宽 2176，每行真正个数用 `sparse_mla_top_k_lens`；bmm1_scale = 256^-0.5；一次不超过 65535 行；out 由调用者分配。
  工作区引擎给 413,138,944 字节；128 MiB 跑到 4608 行够用（实测）。

### 短上下文的 prefill：普通 attention（`dsa.short_prefill_attention` = AttendAll）
- 整批 prefill 请求的上下文都 ≤ 2048（index_topk）、没有开 HiSparse 和 `sparse_mla_force_mqa`、不是 ShardQ 的步、也不是 PCP+DCP 时（`sparse_mla_attention.py:138, 451`），引擎的 prefill 行走 `MLACommonBaseImpl.forward_mha`（`mla_attention.py:1068, 3315`），decode 行仍走上面的稀疏 attention。
  indexer 照样算完（写因果下标，不打分）。IR 默认导出的是 `SparseSelected`；加 `--short-prefill-attention attend-all` 导出这条路，它的 kernel 还没有 profile.db 的行，没有预测时间，也还没有执行适配器。
- `kv_b_proj(latent)` 得到 [rows, heads, 512]，前 256 是 key，后 256 是 value，直接切开用，不拷贝。
- `prefill_backend.run_prefill_new_tokens(q, k, v, return_softmax_lse=有前文)`（`v1/attention/backends/mla/prefill/flash_attn.py:468`）：底下是 `flash_attn_varlen_func`，causal，各请求用 `query_start_loc` 分界。
- 有请求续接时：`gather_and_maybe_dequant_cache`（`_custom_ops.py:3415`）把前文从 cache 拷出来并还原成 bf16 → 再过一次 `kv_b_proj` → `run_prefill_context_chunk`（`:492`，不带 mask，返回 LSE）→
  `merge_attn_states(output, prefix_output, prefix_lse, suffix_output, suffix_lse)`（`v1/attention/ops/merge_attn_states.py:71`）。logsumexp 的布局是 [heads, rows]，IR 记成 [rows, heads]。
  前文太长时引擎分几块做（`chunked_context.chunks`），IR 只写一块。
- 另有一条 masked MHA（上下文更长也走 `forward_mha`，`mla_attention.py:1297`），只在 KV cache 不量化时才可能用（`sparse_mla_attention.py:101`）；本部署的 cache 是 fp8，走不到，IR 没有写。
- 没有续接时结果 `output.copy_()` 进输出缓冲的 prefill 行。

### 按 token 分 prefill query（ShardQ，`--prefill-query-sharding by-tokens`）
- 每步怎么分、交换缓冲的大小和寿命、哪两个对象要标 `use_shardq`，看 IR 顶层的 `query_sharding`；每次调用的接口（返回什么、行号从哪数起、请求号怎么重排）看它的 `note`。这里只写 IR 里没有的。
- 引擎 TP>1 默认开（`attention_config.sparse_mla_shard_q`，`config/attention.py:150`）；IR 默认导出 by-heads，和关掉它的引擎一样。开关之外的条件在 `sparse_mla_attention.py:771-780`：FlashInfer 支持 sparse MLA、不用 HiSparse、DCP、PCP 都是 1、cudagraph 不是 FULL。
- 每步再判断一次（`v1/attention/ops/shardq.py:92-143`）：条件是 `query_sharding.rule` 那四条，下限是引擎参数 `sparse_mla_shard_q_min_tokens`（默认 1024，导出用 `--shard-q-min-tokens`）。只算这一步行数多于 1 + num_speculative_tokens 的请求：
  更短的，包括 1 行的续接，引擎算 decode。不成立时整步按头分，和关掉时相同；成立时不走普通 attention 那条路。
- 元数据由两个 builder 各建一次：`sparse_mla_attention.py:297-300, 483-486`（latent cache）和 `v1/attention/backends/mla/indexer.py:1000-1012, 1552-1590`（池 cache）。原版引擎在建 attention 层时标这两个对象（`mla_attention.py:612-631`）。
- indexer（`models/glm5next/nvidia/sparse_indexer.py:325-483`）：量化后的 query、每头权重、position 用 `x[row_ids]` 取“全部 decode 行 + 本 rank 的 prefill 行”，只给这些 prefill 行打分、选池、展开，结果从下标缓冲的 decode 行之后紧接着写。
  key 的 gather 仍是请求的全部池；写池、写 latent cache、q 吸收、量化、v up 都是全部行。行重排之后每行的 ks、ke 要跟着它原来的请求走。
- `shardq.shard_q`（`:279`）：fp8 query [rows, heads/tp, 512] → [本 rank 行, heads, 512]；`shardq.unshard_out`（`:325`）：bf16 [本 rank 行, heads, 512] → 写回 [rows, heads/tp, 512] 里 prefill 行的原位。
  直接写其他 rank 的 NVLink 对称内存，写之前、写之后各一次 barrier（各是一个 kernel）。所有 rank 要按同样次序执行到这里。没有对称内存时引擎改用 NCCL all-to-all，IR 没有写。
- 有 decode 行时，decode 行先单独按头跑一次稀疏 attention（heads/tp 个头），再用全部头跑本 rank 的 prefill 行（`sparse_mla_attention.py:177-207, 838-856`）；两次读同一份 MLA cache。decode 的输出最后拷回输出缓冲开头，引擎里是一次连续 memcpy。
- 每步还有一次给这条路建行号等元数据的小 kernel（多 8 个，约 22 µs，实测），IR 没有写。

## TP

### all-reduce
- 适配器直接用注册的 runner（`adapters/comm.py`）。引擎的调用没有在本实验里核对：未验证。

### logits 的 all-gather（`logits_all_gather`、`logits_layout_copy`）
- **是 all-gather，不是 all-reduce**：slot 的 kind 写 `all_reduce`、大小写一半，只是借它的行计价；要照 `math`（`all_gather_columns`）执行，别把 `adapters/comm.py` 的 `nccl` all-reduce 用在这里。
- 引擎：`logits_processor.py:122-133, 180-206` → `cuda_communicator.py:487-524`。每个 rank 的 [rows, 38720] bf16 按 rank 收进 [tp·rows, 38720]，再 `reshape([tp, rows, 38720]).movedim(0, 1).reshape([rows, 154880])`；行数大于 1 时最后的 reshape 要拷贝一次。
  词表先补到 64 的倍数再切，收完切回原宽；154880 本来就整除，没有补。
