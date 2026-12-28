//! 一次调用算的是什么、常数是多少：只给读录制和执行 IR 的人和执行器看（[`crate::unison::export`] 写成调用的 `math`）。
//!
//! 不进 kernel 的 config、profile 查询键和 `fold_key`：改常数不改计价。值为 None 的字段是还没查到出处、或还没从模型的 config
//! 接进来，不要当成“没有这个常数”。

use serde::Serialize;

use crate::unison::op::QueryShardExchange;

/// mHC 的 post multiplier：checkpoint 和 config 都没有，引擎里写死。
/// 出处（vLLM 5629b2614）：`models/glm5next/common/model.py` 的 `_MHC_POST_MULT_VALUE`，
/// `models/deepseek_v4/nvidia/model.py`、`models/deepseek_v41/nvidia/model.py` 的 `hc_post_alpha`。
pub const MHC_POST_MULTIPLIER: f64 = 2.0;

/// 带门的输出 norm 的 eps：`FusedRMSNormGated` 的默认参数，GLM-5.3-Flash 和 Kimi K3 建它时都没有另给。
/// 出处（vLLM 5629b2614）：`third_party/flash_linear_attention/ops/kda.py`、`models/glm5next/common/kda.py`、`models/kimi_k3/nvidia/kda.py`。
pub const FUSED_RMS_NORM_GATED_EPS: f64 = 1e-5;

/// gate 行数不超过它时，vLLM 换成 bf16 输入、fp32 输出的低延迟 kernel（和 cuBLAS 的差在末几位）。
/// 出处（vLLM 5629b2614）：`model_executor/layers/fused_moe/router/gate_linear.py` 的 `GateLinear.LL_BF16_MAX_TOKENS`、
/// `model_executor/kernels/linear/cute_dsl/ll_bf16.py` 的 `ll_bf16_gemm`。
pub const ROUTER_GATE_LOW_LATENCY_MAX_ROWS: u32 = 16;
pub const ROUTER_GATE_LOW_LATENCY_KERNEL: &str = "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm";

/// kpool indexer 的 key 那个 LayerNorm 的 eps，config 里没有。
/// 出处（vLLM 5629b2614）：`models/glm5next/common/attention.py` 的 `self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)`。
pub const INDEX_KEY_LAYER_NORM_EPS: f64 = 1e-6;

/// indexer 的 query 和池 key 按行量化成 fp8 的两个常数：scale = 2^⌈log2(max(absmax, absmax_floor) / fp8_max)⌉，存的是 y / scale。
/// 出处（vLLM 5629b2614）：`models/glm5next/nvidia/ops/kpool_compress.py`，query 的 `_fwht_quant_kernel` 和写池的两个 kernel 都写死这一组。
pub const INDEX_FP8_QUANT: PowerOfTwoFp8Quant = PowerOfTwoFp8Quant { absmax_floor: 1e-4, fp8_max: 448.0 };

/// 状态搬运在 vLLM 里的真实 kernel；计价按 elementwise 的字节，backend 不是它们。
/// 出处（vLLM 5629b2614）：`models/glm5next/common/kda.py` 的 `_forward` 在 chunk kernel 前后各调一次。
pub const GATHER_STATE_KERNEL: &str = "vllm.model_executor.layers.mamba.ops.gather_initial_states.gather_initial_states";
pub const SCATTER_STATE_KERNEL: &str = "vllm.model_executor.layers.mamba.ops.scatter_states.scatter_states";

/// 逐块量化的常数。出处（vLLM 5629b2614）：`model_executor/layers/quantization/utils/fp8_utils.py` 的 `per_token_group_quant_fp8`。
pub const BLOCK_FP8_QUANT: PowerOfTwoFp8Quant = PowerOfTwoFp8Quant { absmax_floor: 1e-10, fp8_max: 448.0 };

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OpMath {
    /// left + right。
    Add,
    /// silu(min(gate, limit)) · clamp(up, −limit, limit)；输入前一半是 gate。
    ClampedSwiglu { limit: Option<f64> },
    Sigmoid,
    /// 把这一迭代 prefill 请求的状态从状态池取出来，值不变；这一段是请求的第一段（之前没有状态）时不读状态池，用 new_request_state。
    GatherRequestState { new_request_state: f64, kernel: &'static str },
    /// 把 prefill 请求的新状态写回状态池，值不变。
    ScatterRequestState { kernel: &'static str },
    /// 每行每 group_size 个元素一组，按 [`PowerOfTwoFp8Quant`] 量化成 fp8。
    BlockFp8Quant { group_size: u32, #[serde(flatten)] quant: PowerOfTwoFp8Quant, scale_layout: BlockScaleLayout },
    /// x / sqrt(mean(x²) + eps) · weight。
    RmsNorm { eps: Option<f64> },
    /// (x − mean) / sqrt(var + eps) · weight + bias，在 fp32 里算。
    LayerNorm { eps: f64, reduction: ReductionKernel },
    /// 同一个张量复制成 copies 份，放在新的一维（[rows, copies, …]）。
    CopyStreams { copies: u32 },
    /// 沿 [rows, count, …] 的第二维取平均。
    MeanOfStreams { count: u32 },
    ToFp32,
    /// 没有自己的 IR 张量的小发射（下标、掩码、长度）：formula 是它算的式子。
    Launch { formula: &'static str },
    /// 把融合投影的一行拆开：latents 做 RMSNorm（latent_norm_eps 为 None 时不做，由后面的 norm 做），index_key 做 LayerNorm。
    /// pool_update 有值时另外把 latent kv 写进 MLA cache、把 index_key 和 gate_score 写进 indexer 的 cache（同 [`OpMath::UpdatePools`]）。
    SplitHiddenRows { latent_norm_eps: Option<f64>, index_key_norm_eps: f64, pool_update: Option<PoolCompressionMath> },
    /// 每行（一个头）y = H·x / sqrt(列数)，H 是 ±1 的 Hadamard 矩阵（Sylvester 次序），y 舍入到 bf16 再按 [`PowerOfTwoFp8Quant`] 量化。
    /// weight_scale 有值时另外算 [`OpMath::IndexerWeightScale`]。
    HadamardFp8Quant { #[serde(flatten)] quant: PowerOfTwoFp8Quant, weight_scale: Option<f64> },
    /// 每头权重 · 这个头的 query 量化 scale · scale；scale = index_head_dim^-0.5 · index_heads^-0.5。
    IndexerWeightScale { scale: f64 },
    /// prefill 的第 i 行取出以它结尾的一池：out[i, o] = x[max(i − (tokens_per_pool − 1), 0) + o]。i 从这一迭代的第一个 prefill 行数起，
    /// decode 行不读；key 和 gate_score 各取一次。
    GatherPools { tokens_per_pool: u32 },
    /// 位置 p 满足 p % tokens_per_pool = tokens_per_pool − 1 的 prefill 行（且不是这一迭代最前面的 tokens_per_pool − 1 个 prefill 行）结束第 p / tokens_per_pool 个池：
    /// 按 [`PoolCompressionMath`] 压成一个 key 写进 pool_cache。其余行不写。
    WritePools(PoolCompressionMath),
    /// 每个 prefill 请求这一段的最后 tokens_per_pool 个 token：tail_cache[请求, 0, p % ring] = key，tail_cache[请求, 1, p % ring] = gate_score，
    /// 供 decode 接着凑池。ring 是 tail_cache 的第三维。
    SeedPoolTail { tokens_per_pool: u32 },
    /// 每个 decode 行：把 key 和 gate_score 写进 tail_cache（位置同 [`OpMath::SeedPoolTail`]）；这个 token 结束一池时，从 tail_cache 读回整池，
    /// 按 [`PoolCompressionMath`] 压成一个 key 写进 pool_cache。
    UpdatePools(PoolCompressionMath),
    /// logits[行, 池] = Σ_头 weights[头] · max(query[头] · 池的 key, 0) · 池的 scale；位置 p 的行看得到 (p + 1) / tokens_per_pool 个池（向下取整）。
    PoolLogits { tokens_per_pool: u32 },
    /// 每行选 logits 最大的 count 个池，次序不定；看得到的不足 count 个时其余填 −1。
    SelectPools { count: u32 },
    /// prefill 行的 [`OpMath::PoolLogits`] 和 [`OpMath::SelectPools`]，key 读 [`OpMath::GatherPoolKeys`] 取好的那一份。
    ScoreAndSelectPools { tokens_per_pool: u32, count: u32 },
    /// 打分前把 prefill 请求散在各页的池 key 和 scale 拷成连续的一份，每个请求 ⌊上下文长度 / tokens_per_pool⌋ 个池：vLLM 的 `cp_gather_indexer_k_quant_cache`。
    GatherPoolKeys { tokens_per_pool: u32 },
    /// 选中的池号从 int32 转成 int64。
    ToInt64 { rows: RowGroup },
    /// 池 → token 下标：第 j 个池给出 pool · tokens_per_pool + o（o < tokens_per_pool；pool 是 −1 时全为 −1），后面接还没满的池里的 token
    /// [⌊长度 / tokens_per_pool⌋ · tokens_per_pool, 长度)，不足填 −1；长度 = 位置 + 1。只算 rows 这些行：prefill 行和 decode 行各发射一次，先 prefill。
    ExpandPools { tokens_per_pool: u32, rows: RowGroup },
    /// 整个下标缓冲（全部行、全部列）写成 value。
    ClearTokenIndices { value: i32 },
    /// 展开的下标拷进下标缓冲 rows 这些行的前几列，其余列保持 −1。
    WriteTokenIndices { rows: RowGroup },
    /// 上下文都不超过 index_topk、没有打分时：rows 这些行的第 c 列写 c（c ≤ 位置），其余写 −1。
    WriteCausalIndices { rows: RowGroup },
    /// latent_kv / cache_scale 转成 fp8，按每行的 (请求, 位置) 写进 MLA cache。
    WriteLatentCache { cache_scale: f64 },
    /// 输出 = softmax(query · kᵀ · softmax_scale) · v，k 和 v 都是 cache 里同一份 latent，只看 token_indices 里不是 −1 的位置；没有 rope。
    /// 读出来的 k、v 乘 cache_scale。这一迭代的 latent 已由前面的 [`OpMath::WriteLatentCache`] 写进去。
    SparseMla { softmax_scale: f64, cache_scale: f64, rows: SparseMlaRows },
    /// 每个 prefill 请求的稠密 attention：softmax(q · kᵀ · softmax_scale) · v。keys 说明看哪些 key；returns_lse 时另外给出每个 (行, 头) 的 logsumexp。
    DenseAttention { softmax_scale: f64, keys: DenseAttentionKeys, returns_lse: bool },
    /// 把 prefill 请求已经在 MLA cache 里的前文按请求拷成连续的 [前文 token 数之和, latent]，fp8 乘 cache_scale 还原成激活的 dtype。
    GatherLatentCache { cache_scale: f64 },
    /// 两段不相交的 key 各算的 attention 合成一次：w = exp(lse − max(lse_a, lse_b))，输出 = (w_a · a + w_b · b) / (w_a + w_b)。
    MergeByLogsumexp,
    /// 把输入写进输出的同一段行，数值不变。
    CopyRows,
    /// 取这个 rank 要算的行：输出先是全部 decode 行，再是 ShardQ 分给这个 rank 的 prefill 行（[`OpMath::QueryShardExchange`] 的分法，行号升序）。
    SelectShardRows { rank_count: u32, blocks_per_request: u32 },
    /// ShardQ 的跨 rank 换分片，只换 prefill 行。每个 prefill 请求这一段的 len 个 token 切成 blocks_per_request = 2 · rank_count 块，第 b 块是
    /// [⌊b · len / 块数⌋, ⌊(b + 1) · len / 块数⌋)，归第 min(b, 块数 − 1 − b) 个 rank。
    /// - HeadsToTokens：每个 rank 有全部 prefill 行、自己的 heads_per_rank 个头 → 自己分到的行（行号升序）、全部头（第 r · heads_per_rank 个头起是 rank r 的）；
    /// - TokensToHeads：反过来，每行写回它原来的行号。
    QueryShardExchange { direction: QueryShardExchange, rank_count: u32, heads_per_rank: u32, blocks_per_request: u32 },
    /// 各 rank 的 [rows, shard] 收到每个 rank：输出的第 r · shard 列起是 rank r 的。
    AllGatherColumns { rank_count: u32 },
    /// all-gather 收来的是一个 rank 接一个 rank 的 [rank_count, rows, shard]：拷成每行连续的 [rows, rank_count · shard]，数值不变。
    GatheredRanksToRows { rank_count: u32 },
    /// x / scale 转成 fp8；None 是没有核对过这个模型的 scale。
    StaticFp8Quant { scale: Option<f64> },
    /// RMSNorm 再乘 sigmoid(gate)，每个头一行。
    SigmoidGatedRmsNorm { eps: Option<f64> },
    ShortConv(ShortConvMath),
    /// gate = gate_lower_bound · sigmoid(exp(a_log) · (gate_logits + dt_bias))。q 和 k 的 L2 归一化、beta 的 sigmoid 都在 kernel 里。
    Kda { gate_lower_bound: Option<f64> },
    /// 短卷积和 KDA 一次发射。
    ShortConvKda { conv: ShortConvMath, gate_lower_bound: Option<f64> },
    Mhc(MhcMath),
    /// 流[j] = Σᵢ comb_mix[i, j] · 流[i] + post_mix[j] · 子层输出；post_multiplier 已经乘在 post_mix 里。
    MhcPost,
    /// 先 post（同 [`OpMath::MhcPost`]），再把各路混成一路（系数同 [`MhcMath`] 的 pre，scale 只有一个），最后 RMSNorm。
    MhcHead { mixing_norm_eps: Option<f64>, pre_eps: Option<f64>, output_norm_eps: Option<f64> },
    /// logits = hidden · weightᵀ，输出 fp32。引擎按行数选 kernel：不超过 low_latency_max_rows 行用 low_latency_kernel（直接输出 fp32，
    /// 和另一个差在末几位），再多用 fp32 输出的 cuBLAS GEMM。slot 的 backend 是计价查的那个，部署可以对所有行数都用同一个。
    RouterGate { low_latency_max_rows: u32, low_latency_kernel: &'static str },
    /// 从 logits 选 top-k 专家和它们的权重。
    SelectExperts(RouterMath),
    /// 选专家、专家的 SwiGLU MLP、按权重合并。操作数已经是选好的 top-k 时，router 记的是选它们用的规则。
    FusedMoe(FusedMoeMath),
    /// 同 [`OpMath::FusedMoe`]，专家已经选好，跨 EP rank 的收发和共享专家也在这次发射里。
    MegaMoe { swiglu_limit: Option<f64> },
}

/// 一次发射算这一迭代的哪些行。行序是 decode 在前、prefill 在后。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RowGroup {
    Decode,
    Prefill,
}

/// 一次稀疏 attention 算这一迭代的哪些行。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseMlaRows {
    /// decode 行，接着 prefill 行。
    All,
    Decode,
    /// ShardQ 分给这个 rank 的 prefill 行，行号升序（见 [`OpMath::QueryShardExchange`]）。
    PrefillShard,
}

/// 稠密 attention 的一行看哪些 key。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseAttentionKeys {
    /// 同一个请求这一迭代的 token 里，自己和之前的。
    NewTokensCausal,
    /// 同一个请求已经在 cache 里的全部前文。
    CachedPrefix,
}

/// torch.compile 生成的 reduction kernel 是哪一种：两种的末位可以不同。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionKernel {
    /// 一次把整行放进一个 block 求和（inductor 的 `triton_per_*`）。权重不是 `torch.nn.Parameter` 时 inductor 会改用循环求和的 `triton_red_*`。
    Persistent,
}

impl OpMath {
    /// The kernel that computes this allocates nothing beside its outputs. Measured for vLLM 5629b2614 on a B200 (Slurm job 33484,
    /// 512, 768 and 1024 decode rows, second and later runs): the peak above the outputs was 0 bytes in torch's allocator, and the
    /// memory outside it, which the driver gives in steps of 2 MiB, did not change. False where that was not run.
    pub fn uses_operands_only(&self) -> bool {
        matches!(self, OpMath::Add | OpMath::ClampedSwiglu { .. } | OpMath::ToFp32 | OpMath::LayerNorm { .. } | OpMath::IndexerWeightScale { .. }
            | OpMath::ToInt64 { .. } | OpMath::ExpandPools { .. } | OpMath::ClearTokenIndices { .. } | OpMath::WriteTokenIndices { .. })
    }

    /// 只看公式容易写错的地方。和 `math` 一起导出（调用的 `note`）。
    pub fn note(&self) -> Option<&'static str> {
        Some(match self {
            OpMath::LayerNorm { reduction: ReductionKernel::Persistent, .. } =>
                "persistent reduction：weight 和 bias 传 torch.nn.Parameter，否则 torch.compile 生成循环 reduction，末位不同。XBLOCK 由自动调优选（候选 1、8、32），\
                 引擎的结果等价于 XBLOCK=1，8 和 32 差末位",
            OpMath::CopyStreams { .. } => "mHC 的展开：每份都是同一个词向量，没有权重，也不除以份数",
            OpMath::MeanOfStreams { .. } => "mHC 的收缩：几路取算术平均，没有权重",
            OpMath::GatherPools { .. } => "这一迭代的 prefill 行数少于 tokens_per_pool 时，引擎不发射这次取数，也不写池",
            OpMath::WritePools(_) =>
                "只写整池都在这一段里的池。续接的 chunk 起点不在池边界上时，跨过起点的那个池不写，也不会用 tail_cache 里的旧 key 补；引擎假定 chunk 起点对齐到池边界。\
                 pools_per_page 是计价用的页大小；引擎每页多少个池看 pool_cache 的第二维（block_size / tokens_per_pool）",
            OpMath::SeedPoolTail { .. } =>
                "按请求写，不管 chunk 起点是否对齐。只有 1 个 token 的新请求在 DSA 里算 decode 行（走 update_pools），在 KDA 里算 prefill 行",
            OpMath::UpdatePools(_) =>
                "先写 tail_cache 再判断是否凑满一池。只有 1 个 token 的新请求在 DSA 里也算 decode 行，走这里；在 KDA 里它算 prefill 行。\
                 pools_per_page 是计价用的页大小；引擎每页多少个池看 pool_cache 的第二维（block_size / tokens_per_pool）",
            OpMath::ClearTokenIndices { .. } => "每次迭代都要重填：缓冲由各层轮流用",
            OpMath::ToInt64 { .. } => "IR 的 dtype 没有整数，借 fp32 表示：输入 int32 一个数一列，输出 int64 一个数两列",
            OpMath::WriteCausalIndices { .. } => "四次发射：arange(列数)；广播拷进每一行；mask = 列号 > 位置；mask 处填 −1",
            OpMath::DenseAttention { returns_lse: true, .. } =>
                "vLLM 的 logsumexp 存成 [heads, 行]，和 IR 的 [行, heads] 转置。没有前文的请求在 CachedPrefix 那次里 key 数是 0，logsumexp 是 −inf",
            OpMath::GatherLatentCache { .. } => "输出把各请求的前文首尾相接，请求次序同 prefill_chunk_pairs；前文的 key 和 value 由同一个 kv_b_proj 现算，cache 里只有 latent",
            OpMath::MergeByLogsumexp => "引擎把 +inf 的 logsumexp 当 −inf（空的 key 集合）；两边都是 −inf 时输出 0",
            OpMath::SelectShardRows { .. } =>
                "行数按每个请求 ⌈len / rank_count⌉ 给，是各 rank 里最多的；真实行数是自己两块之和，照 query_shard_exchange 的 math 算。\
                 每行所属的请求、请求的 query 起止、每行的位置也要按选出的行重算：引擎先用原来的 query 起止给每个选出的行查出请求，\
                 位置 = 行号 + 请求的上下文长度 − 请求最后一行的行号 − 1，再按选出的行给每个请求重算起止。key 仍是请求的全部池，不分片",
            OpMath::SparseMla { rows: SparseMlaRows::PrefillShard, .. } =>
                "把选中的 token 换成 cache 下标时，每行的请求号要取这个 rank 的行：req_id_per_token[decode 行数 + 本 rank 的行号]，行号从第一个 prefill 行数起\
                 （顶层 query_sharding 的 rows_by_rank）。照抄整批前几行的请求号会读到别的请求的 cache，不报错。page table 仍是整批请求的，不重排；\
                 token_indices 已经按本 rank 的行排好，从下标缓冲的第（decode 行数）行起",
            OpMath::QueryShardExchange { direction: QueryShardExchange::HeadsToTokens, .. } =>
                "引擎的 shard_q(q, metadata) 收整批的 query，返回两个：decode 行的 query（q 开头的视图，仍按头分片）和这里的输出。\
                 metadata.token_ids 和 local_token_ids 从第一个 prefill 行数起，不是整批的行号。\
                 输出是各层共用的交换缓冲的视图，下一次同方向的交换会覆盖它，要留到以后就先拷走（缓冲见顶层 query_sharding.exchange_buffers）。\
                 对称内存上的一个 kernel，前后各一次 barrier（计价的那一行含两次 barrier），发送方直接写进对方的缓冲。没有对称内存时引擎退回 NCCL all-to-all",
            OpMath::QueryShardExchange { direction: QueryShardExchange::TokensToHeads, .. } =>
                "引擎的 unshard_out(out, metadata, decode_out)：out 是本 rank 的 prefill 行，第三个参数是 decode 行那次稀疏 attention 的输出，没有 decode 行时传 None。\
                 它返回整批的行，decode 行在前；decode_out 的拷贝也在它里面做，IR 把那次拷贝单列成后面的 decode_output_copy，直接调 unshard_out 时不要再拷一次。\
                 这里的输出在那次拷贝之前只有 prefill 行有内容。输出同样是共用缓冲的视图，下一次同方向的交换会覆盖。也含前后两次 barrier",
            OpMath::AllGatherColumns { .. } =>
                "引擎发射的是 NCCL all-gather（dist.all_gather_into_tensor）。计价没有它的行，用消息减半的 all_reduce 代替，所以 slot 的 kind 是 all_reduce：不要照着发 all-reduce。\
                 收来的内存次序是一个 rank 接一个 rank，超过一行时要再拷一次才是这里写的 shape",
            OpMath::GatheredRanksToRows { .. } => "引擎的 movedim(0, 1).reshape(…)：源不连续，是一次 bf16 的跨步拷贝；只有一行时 reshape 不拷贝，不发射",
            OpMath::WriteLatentCache { .. } => "在 q 吸收之前发射，decode 和 prefill 行一次写完；稀疏 attention 会读到这一迭代写的行",
            _ => return None,
        })
    }
}

/// 逐通道的因果卷积，没有 bias。
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ShortConvMath {
    /// 卷积之后的激活。
    pub activation: &'static str,
    /// 请求的第一段（之前没有状态）不读 conv_state，窗口全用这个值。
    pub new_request_state: f64,
    /// decode（含投机验证）的 kernel 把结果写回输入那块存储：输出张量就是输入那块存储，调用者之后不能再读输入。
    /// prefill 的 kernel 总是写新张量。
    pub decode_writes_input: bool,
}

/// 按行量化成 fp8，scale 是 2 的幂：scale = 2^⌈log2(max(absmax, absmax_floor) / fp8_max)⌉，存的是 y / scale 和 scale。
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PowerOfTwoFp8Quant {
    pub absmax_floor: f64,
    pub fp8_max: f64,
}

/// 逐块量化的 scale 怎么放：下游 kernel 实际要的布局。计价字段 `scale_format` 的名字是查 profile.db 用的，可能和这里不同，以这里为准。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockScaleLayout {
    /// [groups, rows] fp32，连续；量化 kernel 直接这样写，之后没有转置的发射。TRT-LLM 的 fused MoE 要它
    /// （5629b2614：`fused_moe/oracle/fp8.py` 的 `is_scale_transposed`）。
    GroupsByRows,
    /// [rows, groups] fp32，连续。3f667d7eb 的 fused MoE 路径先这样写，再由 `op::transpose_block_scale` 转置成 [`Self::GroupsByRows`]。
    RowsByGroups,
    /// [rows, ⌈groups / 4⌉] int32，每个 int32 装 4 个 UE8M0 字节；第二维的步长是 rows 向上取到 4 的倍数。DeepGEMM 要它。
    PackedUe8m0,
}

/// 把一池 tokens_per_pool 个 token 压成一个 indexer key：逐维 w = softmax(gate_score + position_bias，沿池内的 token)，
/// k = Σ w · key（fp32 里算，舍入到 bf16），再做同 query 的 Hadamard 旋转和 [`PowerOfTwoFp8Quant`]。
/// pool_cache 一页里先是全部池的 key 字节，再是每池 4 个相同的 UE8M0 scale 字节。pools_per_page 是计价用的页大小（部署的 cache_block_size）；
/// 引擎一页是 block_size / tokens_per_pool 个池。
///
/// 出处（vLLM 5629b2614）：`models/glm5next/nvidia/ops/kpool_compress.py`。
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PoolCompressionMath {
    pub tokens_per_pool: u32,
    pub pools_per_page: u32,
    #[serde(flatten)]
    pub quant: PowerOfTwoFp8Quant,
}

/// pre：x = 流摊平成 [rows, hc·hidden] 的 fp32；mixes = x · fnᵀ / sqrt(mean(x²) + mixing_norm_eps)，分成 [hc, hc, hc²] 三段，
/// 各乘 scale[0..3] 再加 base 的对应段，得到三组 logits：
/// - pre = sigmoid(·) + pre_eps，子层输入 = rmsnorm(Σᵢ pre[i] · 流[i]) · norm；
/// - post_mix = sigmoid(·) · post_multiplier，[rows, hc, 1]；
/// - comb_mix = softmax(·, 最后一维) + sinkhorn_eps，[rows, hc, hc]，再归一化：先按倒数第二维除以和，之后（最后一维，倒数第二维）交替
///   sinkhorn_iterations − 1 遍；每次的分母都加 sinkhorn_eps。
///
/// 出处（vLLM 5629b2614）：`model_executor/kernels/mhc/torch.py`。
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct MhcMath {
    /// 算混合系数之前，把流归一化的 eps。
    pub mixing_norm_eps: Option<f64>,
    /// 加在 pre 系数上。
    pub pre_eps: Option<f64>,
    pub sinkhorn_eps: Option<f64>,
    pub sinkhorn_iterations: Option<u32>,
    pub post_multiplier: f64,
    /// 子层输入那个 RMSNorm 的 eps。
    pub output_norm_eps: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RouterMath {
    pub top_k: u32,
    pub n_group: u32,
    pub topk_group: u32,
    /// 选中的专家权重最后乘它。
    pub routed_scaling_factor: f64,
    #[serde(flatten)]
    pub rule: RoutingRule,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FusedMoeMath {
    #[serde(flatten)]
    pub router: RouterMath,
    /// 专家的 SwiGLU 截断（同 [`OpMath::ClampedSwiglu`]）。
    pub swiglu_limit: Option<f64>,
}

/// 模型的 config 给的路由规则。
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RoutingRule {
    /// logits → 分数。
    pub scoring: Option<String>,
    /// 选中的 top-k 权重归一化到和为 1。
    pub normalize_selected: Option<bool>,
    /// score_bias 只加在用来排序的分数上，加权用不带 bias 的分数。
    pub bias_only_selects: Option<bool>,
}
