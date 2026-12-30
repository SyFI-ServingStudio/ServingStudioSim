//! What a call computes and with which constants, for readers of the recording and the execution IR and for the executor
//! ([`crate::compile::export`] writes it as the call's `math`).
//!
//! Not part of the kernel config, the profile query key or `fold_key`: changing a constant does not change the price. A field that is None
//! has no source found yet, or is not wired from the model's config yet; do not read it as "this constant does not exist".

use serde::Serialize;

/// mHC's post multiplier, hard-coded in the engine: neither the checkpoint nor the config has it.
/// Source (vLLM 5629b2614): `_MHC_POST_MULT_VALUE` in `models/glm5next/common/model.py`; `hc_post_alpha` in
/// `models/deepseek_v4/nvidia/model.py` and `models/deepseek_v41/nvidia/model.py`.
pub const MHC_POST_MULTIPLIER: f64 = 2.0;

/// eps of the gated output norm: the default of `FusedRMSNormGated`, which GLM-5.3-Flash and Kimi K3 build without passing one. Source
/// (vLLM 5629b2614): `third_party/flash_linear_attention/ops/kda.py`, `models/glm5next/common/kda.py`, `models/kimi_k3/nvidia/kda.py`.
pub const FUSED_RMS_NORM_GATED_EPS: f64 = 1e-5;

/// Up to this many gate rows, vLLM switches to a low-latency kernel with bf16 input and fp32 output (it differs from cuBLAS in the
/// last bits). Source (vLLM 5629b2614): `GateLinear.LL_BF16_MAX_TOKENS` in
/// `model_executor/layers/fused_moe/router/gate_linear.py`, `ll_bf16_gemm` in `model_executor/kernels/linear/cute_dsl/ll_bf16.py`.
pub const ROUTER_GATE_LOW_LATENCY_MAX_ROWS: u32 = 16;
pub const ROUTER_GATE_LOW_LATENCY_KERNEL: &str = "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm";

/// eps of the LayerNorm on the kpool indexer's key; the config does not have it.
/// Source (vLLM 5629b2614): `models/glm5next/common/attention.py`, `self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)`.
pub const INDEX_KEY_LAYER_NORM_EPS: f64 = 1e-6;

/// The constants that quantize the indexer's query and pool keys to fp8 by row: scale = 2^⌈log2(max(absmax, absmax_floor) /
/// fp8_max)⌉, stored y / scale. Source (vLLM 5629b2614): `models/glm5next/nvidia/ops/kpool_compress.py`; the query's
/// `_fwht_quant_kernel` and both pool-writing kernels hard-code them.
pub const INDEX_FP8_QUANT: PowerOfTwoFp8Quant = PowerOfTwoFp8Quant { absmax_floor: 1e-4, fp8_max: 448.0 };

/// The kernels that really move the state in vLLM. The price is elementwise by bytes, so the backend is not one of them.
/// Source (vLLM 5629b2614): `_forward` in `models/glm5next/common/kda.py` calls one before and one after the chunk kernel.
pub const GATHER_STATE_KERNEL: &str = "vllm.model_executor.layers.mamba.ops.gather_initial_states.gather_initial_states";
pub const SCATTER_STATE_KERNEL: &str = "vllm.model_executor.layers.mamba.ops.scatter_states.scatter_states";

/// Constants of blockwise quantization. Source (vLLM 5629b2614): `per_token_group_quant_fp8` in
/// `model_executor/layers/quantization/utils/fp8_utils.py`.
pub const BLOCK_FP8_QUANT: PowerOfTwoFp8Quant = PowerOfTwoFp8Quant { absmax_floor: 1e-10, fp8_max: 448.0 };

/// One ShardQ resharding across ranks (all-to-all).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryShardExchange {
    /// query sharded by head [T, heads/tp, width] → sharded by token with all heads [T/tp, heads, width].
    HeadsToTokens,
    /// Attention output back to sharding by head.
    TokensToHeads,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OpMath {
    /// left + right.
    Add,
    /// silu(min(gate, limit)) · clamp(up, −limit, limit); the first half of the input is gate.
    ClampedSwiglu { limit: Option<f64> },
    Sigmoid,
    /// Reads the iteration's prefill requests' states from the state pool, values unchanged. A request's first chunk has no
    /// earlier state: it uses new_request_state instead of the pool.
    GatherRequestState { new_request_state: f64, kernel: &'static str },
    /// Writes the prefill requests' new states back to the state pool, values unchanged.
    ScatterRequestState { kernel: &'static str },
    /// Quantizes every group_size elements of a row to fp8 by [`PowerOfTwoFp8Quant`].
    BlockFp8Quant { group_size: u32, #[serde(flatten)] quant: PowerOfTwoFp8Quant, scale_layout: BlockScaleLayout },
    /// x / sqrt(mean(x²) + eps) · weight.
    RmsNorm { eps: Option<f64> },
    /// (x − mean) / sqrt(var + eps) · weight + bias, computed in fp32.
    LayerNorm { eps: f64, reduction: ReductionKernel },
    /// `copies` copies of one tensor along a new dimension ([rows, copies, …]).
    CopyStreams { copies: u32 },
    /// The mean over the second dimension of [rows, count, …].
    MeanOfStreams { count: u32 },
    ToFp32,
    /// A small launch without IR tensors of its own (indices, masks, lengths); formula is what it computes.
    Launch { formula: &'static str },
    /// Splits a row of the fused projection: RMSNorm on latents (skipped when latent_norm_eps is None; a later norm does it),
    /// LayerNorm on index_key. With pool_update it also writes the latent KV to the MLA cache, and index_key and gate_score to
    /// the indexer's cache (as [`OpMath::UpdatePools`]).
    SplitHiddenRows { latent_norm_eps: Option<f64>, index_key_norm_eps: f64, pool_update: Option<PoolCompressionMath> },
    /// Per row (one head), y = H·x / sqrt(columns), where H is the ±1 Hadamard matrix in Sylvester order; y is rounded to bf16,
    /// then quantized by [`PowerOfTwoFp8Quant`]. With weight_scale it also computes [`OpMath::IndexerWeightScale`].
    HadamardFp8Quant { #[serde(flatten)] quant: PowerOfTwoFp8Quant, weight_scale: Option<f64> },
    /// Per-head weight · that head's query quantization scale · scale, with scale = index_head_dim^-0.5 · index_heads^-0.5.
    IndexerWeightScale { scale: f64 },
    /// Prefill row i gathers the pool that ends at it: out[i, o] = x[max(i − (tokens_per_pool − 1), 0) + o]. i counts from the
    /// iteration's first prefill row and decode rows are not read. key and gate_score are gathered once each.
    GatherPools { tokens_per_pool: u32 },
    /// A prefill row at position p with p % tokens_per_pool = tokens_per_pool − 1 ends pool p / tokens_per_pool, unless it is
    /// among the iteration's first tokens_per_pool − 1 prefill rows. That pool is compressed by [`PoolCompressionMath`] into one
    /// key in pool_cache. Other rows write nothing.
    WritePools(PoolCompressionMath),
    /// The last tokens_per_pool tokens of each prefill request's chunk: tail_cache[request, 0, p % ring] = key,
    /// tail_cache[request, 1, p % ring] = gate_score, from which decode continues the pool. ring is tail_cache's third dimension.
    SeedPoolTail { tokens_per_pool: u32 },
    /// Each decode row writes key and gate_score to tail_cache (positions as in [`OpMath::SeedPoolTail`]). When its token ends a pool,
    /// it reads the pool back from tail_cache, compresses it by [`PoolCompressionMath`] into one key and writes that to pool_cache.
    UpdatePools(PoolCompressionMath),
    /// logits[row, pool] = Σ_head weights[head] · max(query[head] · the pool's key, 0) · the pool's scale. A row at position p
    /// sees (p + 1) / tokens_per_pool pools, rounded down.
    PoolLogits { tokens_per_pool: u32 },
    /// Selects the `count` pools with the largest logits per row, in no fixed order; when fewer are visible, the rest is −1.
    SelectPools { count: u32 },
    /// [`OpMath::PoolLogits`] and [`OpMath::SelectPools`] for prefill rows, reading the keys that [`OpMath::GatherPoolKeys`] gathered.
    ScoreAndSelectPools { tokens_per_pool: u32, count: u32 },
    /// Before scoring, copies the prefill requests' pool keys and scales from their scattered pages into contiguous storage,
    /// ⌊context length / tokens_per_pool⌋ pools per request: vLLM's `cp_gather_indexer_k_quant_cache`.
    GatherPoolKeys { tokens_per_pool: u32 },
    /// Converts the selected pool indices from int32 to int64.
    ToInt64 { rows: RowGroup },
    /// Pools → token indices: pool j gives pool · tokens_per_pool + o (o < tokens_per_pool; all −1 when pool is −1), followed by
    /// the tokens of the unfinished pool [⌊length / tokens_per_pool⌋ · tokens_per_pool, length), padded with −1; length =
    /// position + 1. Covers only `rows`: prefill rows and decode rows are one launch each, prefill first.
    ExpandPools { tokens_per_pool: u32, rows: RowGroup },
    /// Fills the whole index buffer (every row and column) with value.
    ClearTokenIndices { value: i32 },
    /// Copies the expanded indices into the first columns of `rows` in the index buffer; the other columns stay −1.
    WriteTokenIndices { rows: RowGroup },
    /// For when no context exceeds index_topk and nothing is scored: column c of `rows` gets c if c ≤ position, else −1.
    WriteCausalIndices { rows: RowGroup },
    /// Converts latent_kv / cache_scale to fp8 and writes it to the MLA cache at each row's (request, position).
    WriteLatentCache { cache_scale: f64 },
    /// output = softmax(query · kᵀ · softmax_scale) · v, where k and v are the same latent in the cache, over the positions in
    /// token_indices that are not −1, without rope. k and v are multiplied by cache_scale when read. [`OpMath::WriteLatentCache`]
    /// has already written this iteration's latents.
    SparseMla { softmax_scale: f64, cache_scale: f64, rows: SparseMlaRows },
    /// Dense attention per prefill request: softmax(q · kᵀ · softmax_scale) · v. `keys` says which keys are visible; with
    /// returns_lse it also returns the logsumexp of each (row, head).
    DenseAttention { softmax_scale: f64, keys: DenseAttentionKeys, returns_lse: bool },
    /// Copies the prefill requests' prefixes from the MLA cache into contiguous [total prefix tokens, latent], one request after
    /// another, converting fp8 back to the activation dtype by multiplying cache_scale.
    GatherLatentCache { cache_scale: f64 },
    /// Merges two attentions over disjoint keys: w = exp(lse − max(lse_a, lse_b)), output = (w_a · a + w_b · b) / (w_a + w_b).
    MergeByLogsumexp,
    /// Writes the input to the same rows of the output, values unchanged.
    CopyRows,
    /// Selects the rows this rank computes: all decode rows, then the prefill rows ShardQ gives this rank (sharded as in
    /// [`OpMath::QueryShardExchange`], ascending row index).
    SelectShardRows { rank_count: u32, blocks_per_request: u32 },
    /// ShardQ's resharding across ranks, prefill rows only. A prefill request's chunk of len tokens is cut into blocks_per_request =
    /// 2 · rank_count blocks. Block b is [⌊b · len / blocks⌋, ⌊(b + 1) · len / blocks⌋) and belongs to rank min(b, blocks − 1 − b).
    /// - HeadsToTokens: from all prefill rows with the rank's own heads_per_rank heads, to the rank's own rows (ascending) with all
    ///   heads (rank r's start at head r · heads_per_rank);
    /// - TokensToHeads: the reverse; every row goes back to its original row index.
    QueryShardExchange { direction: QueryShardExchange, rank_count: u32, heads_per_rank: u32, blocks_per_request: u32 },
    /// Every rank receives all ranks' [rows, shard]; rank r's columns start at r · shard in the output.
    AllGatherColumns { rank_count: u32 },
    /// The all-gather receives [rank_count, rows, shard], one rank after another; copies it to [rows, rank_count · shard],
    /// contiguous per row, values unchanged.
    GatheredRanksToRows { rank_count: u32 },
    /// x / scale converted to fp8. None: this model's scale has not been checked.
    StaticFp8Quant { scale: Option<f64> },
    /// RMSNorm, then times sigmoid(gate); one row per head.
    SigmoidGatedRmsNorm { eps: Option<f64> },
    ShortConv(ShortConvMath),
    /// gate = gate_lower_bound · sigmoid(exp(a_log) · (gate_logits + dt_bias)). The L2 normalization of q and k and beta's
    /// sigmoid are in the kernel.
    Kda { gate_lower_bound: Option<f64> },
    /// Short convolution and KDA in one launch.
    ShortConvKda { conv: ShortConvMath, gate_lower_bound: Option<f64> },
    Mhc(MhcMath),
    /// stream[j] = Σᵢ comb_mix[i, j] · stream[i] + post_mix[j] · sublayer output; post_mix already contains post_multiplier.
    MhcPost,
    /// Post (as [`OpMath::MhcPost`]), then mix the streams into one (coefficients as [`MhcMath`]'s pre, with a single scale), then RMSNorm.
    MhcHead { mixing_norm_eps: Option<f64>, pre_eps: Option<f64>, output_norm_eps: Option<f64> },
    /// logits = hidden · weightᵀ, fp32 output. The engine picks the kernel by row count: up to low_latency_max_rows,
    /// low_latency_kernel (fp32 output directly, differing in the last bits); above, a cuBLAS GEMM with fp32 output. The slot's
    /// backend is the one pricing queries, and a deployment may use one for all row counts.
    RouterGate { low_latency_max_rows: u32, low_latency_kernel: &'static str },
    /// Selects the top-k experts and their weights from logits.
    SelectExperts(RouterMath),
    /// Selects experts, runs their SwiGLU MLPs and merges by weight. When the operand is an already selected top-k, router
    /// records the rule that selected it.
    FusedMoe(FusedMoeMath),
    /// [`OpMath::FusedMoe`] with experts already selected; the launch also does the transfers across EP ranks and the shared experts.
    MegaMoe { swiglu_limit: Option<f64> },
}

/// Which of the iteration's rows a launch computes. Rows are ordered decode first, then prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RowGroup {
    Decode,
    Prefill,
}

/// Which of the iteration's rows a sparse attention computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseMlaRows {
    /// Decode rows, then prefill rows.
    All,
    Decode,
    /// The prefill rows ShardQ gives this rank, by ascending row index (see [`OpMath::QueryShardExchange`]).
    PrefillShard,
}

/// Which keys a dense attention row sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseAttentionKeys {
    /// The same request's tokens in this iteration, up to and including itself.
    NewTokensCausal,
    /// The same request's whole prefix already in the cache.
    CachedPrefix,
}

/// Which reduction kernel torch.compile generates; the two kinds can differ in the last bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionKernel {
    /// Sums a whole row in one block (inductor's `triton_per_*`). When the weight is not a `torch.nn.Parameter`, inductor uses
    /// the looping `triton_red_*` instead.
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

    /// Only where the formula is easy to get wrong. Exported with `math` (the call's `note`).
    pub fn note(&self) -> Option<&'static str> {
        Some(match self {
            OpMath::LayerNorm { reduction: ReductionKernel::Persistent, .. } =>
                "persistent reduction: pass weight and bias as torch.nn.Parameter, otherwise torch.compile generates a looping reduction that differs in the \
                 last bits. Autotuning picks XBLOCK (candidates 1, 8, 32); the engine's result equals XBLOCK=1, and 8 and 32 differ in the last bits",
            OpMath::CopyStreams { .. } => "mHC's expansion: every copy is the same token embedding, without weights and without dividing by the number of copies",
            OpMath::MeanOfStreams { .. } => "mHC's contraction: the arithmetic mean of the streams, without weights",
            OpMath::GatherPools { .. } => "when the iteration has fewer prefill rows than tokens_per_pool, the engine launches neither this gather nor the pool write",
            OpMath::WritePools(_) =>
                "writes only pools that lie entirely in this chunk. When a continued chunk does not start on a pool boundary, the pool across its start is not \
                 written, nor completed from old keys in tail_cache; the engine assumes chunks start on pool boundaries. \
                 pools_per_page is the page size used for pricing; the engine's pools per page is pool_cache's second dimension (block_size / tokens_per_pool)",
            OpMath::SeedPoolTail { .. } =>
                "written per request, whether or not the chunk start is aligned. A new request with only 1 token is a decode row in DSA (update_pools handles \
                 it) and a prefill row in KDA",
            OpMath::UpdatePools(_) =>
                "writes tail_cache first, then checks whether a pool is full. A new request with only 1 token is also a decode row in DSA and is handled here; \
                 in KDA it is a prefill row. \
                 pools_per_page is the page size used for pricing; the engine's pools per page is pool_cache's second dimension (block_size / tokens_per_pool)",
            OpMath::ClearTokenIndices { .. } => "refilled in every iteration: the layers take turns using the buffer",
            OpMath::ToInt64 { .. } => "the IR's dtypes have no integers, so fp32 stands in: the int32 input has one column per number, the int64 output two",
            OpMath::WriteCausalIndices { .. } => "four launches: arange(columns); broadcast copy to every row; mask = column index > position; fill −1 where mask is set",
            OpMath::DenseAttention { returns_lse: true, .. } =>
                "vLLM stores the logsumexp as [heads, rows], the transpose of the IR's [rows, heads]. In the CachedPrefix launch a request without a prefix has \
                 0 keys and its logsumexp is −inf",
            OpMath::GatherLatentCache { .. } => "the output joins the requests' prefixes end to end, in the order of prefill_chunk_pairs; the prefix keys and values are computed from it by the same \
                 kv_b_proj, because the cache only holds latents",
            OpMath::MergeByLogsumexp => "the engine treats a logsumexp of +inf as −inf (an empty key set); when both sides are −inf the output is 0",
            OpMath::SelectShardRows { .. } =>
                "the row count is ⌈len / rank_count⌉ per request, the most of any rank; the real count is the sum of the rank's two blocks, as in \
                 query_shard_exchange's math. Each row's request, each request's query start and end, and each row's position must also be recomputed for the \
                 selected rows: the engine first uses the old query starts and ends to find each selected row's request, with \
                 position = row index + the request's context length − the row index of the request's last row − 1, then recomputes each request's start and end \
                 over the selected rows. The keys are still all of the request's pools, not sharded",
            OpMath::SparseMla { rows: SparseMlaRows::PrefillShard, .. } =>
                "when mapping selected tokens to cache indices, take each row's request index from this rank's rows: req_id_per_token[decode rows + this rank's \
                 row index], where the row index counts from the first prefill row (rows_by_rank in the top-level query_sharding). Using the request indices of \
                 the batch's first rows reads other requests' cache without an error. The page table is still the whole batch's, not reordered; \
                 token_indices is already ordered by this rank's rows, starting at row (decode rows) of the index buffer",
            OpMath::QueryShardExchange { direction: QueryShardExchange::HeadsToTokens, .. } =>
                "the engine's shard_q(q, metadata) takes the whole batch's query and returns two tensors: the decode rows' query (a view of the start of q, still \
                 sharded by head) and the output here. metadata.token_ids and local_token_ids count from the first prefill row, not from the batch's first row. \
                 The output is a view of an exchange buffer all layers share, and the next exchange in the same direction overwrites it: copy it first to keep \
                 it (for the buffers see the top-level query_sharding.exchange_buffers). It is one kernel on symmetric memory with a barrier before and after \
                 (the row used for pricing includes both barriers); the sender writes directly into the peer's buffer. Without symmetric memory the engine \
                 falls back to an NCCL all-to-all",
            OpMath::QueryShardExchange { direction: QueryShardExchange::TokensToHeads, .. } =>
                "the engine's unshard_out(out, metadata, decode_out): out is this rank's prefill rows; the third argument is the output of the decode rows' \
                 sparse attention, or None without decode rows. It returns the whole batch's rows, decode rows first, and also copies decode_out itself. The IR \
                 lists that copy separately as the later decode_output_copy, so do not copy again when calling unshard_out directly. Before that copy, only the \
                 prefill rows of the output here have content. The output is also a view of a shared buffer that the next exchange in the same direction \
                 overwrites. It also includes the barriers before and after",
            OpMath::AllGatherColumns { .. } =>
                "the engine launches an NCCL all-gather (dist.all_gather_into_tensor). Pricing has no row for it and uses an all_reduce with half the message \
                 instead, which is why the slot's kind is all_reduce: do not launch an all-reduce because of it. The data arrives in memory one rank after \
                 another; with more than one row, another copy is needed to get the shape written here",
            OpMath::GatheredRanksToRows { .. } => "the engine's movedim(0, 1).reshape(…): the source is not contiguous, so this is one strided bf16 copy; with a single row reshape does not copy \
                 and nothing launches",
            OpMath::WriteLatentCache { .. } => "launches before q's absorption and writes decode and prefill rows together; the sparse attention reads the rows written in this iteration",
            _ => return None,
        })
    }
}

/// Depthwise causal convolution without bias.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ShortConvMath {
    /// The activation after the convolution.
    pub activation: &'static str,
    /// A request's first chunk has no earlier state: it does not read conv_state and fills the window with this value.
    pub new_request_state: f64,
    /// The decode kernel (speculative verify included) writes its result into the input's storage, so the output tensor is that
    /// storage and the caller can no longer read the input. The prefill kernel always writes a new tensor.
    pub decode_writes_input: bool,
}

/// Quantizes by row to fp8 with a power-of-2 scale: scale = 2^⌈log2(max(absmax, absmax_floor) / fp8_max)⌉; stores y / scale and scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PowerOfTwoFp8Quant {
    pub absmax_floor: f64,
    pub fp8_max: f64,
}

/// The scale layout of blockwise quantization that the downstream kernel really needs. The pricing field `scale_format` holds
/// names for querying profile.db and may differ; this one is right.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockScaleLayout {
    /// [groups, rows] fp32, contiguous. The quantization kernel writes it this way, with no transpose launch after it. TRT-LLM's
    /// fused MoE needs it (5629b2614: `is_scale_transposed` in `fused_moe/oracle/fp8.py`).
    GroupsByRows,
    /// [rows, groups] fp32, contiguous. 3f667d7eb's fused MoE path writes this first; `op::transpose_block_scale` then transposes
    /// it to [`Self::GroupsByRows`].
    RowsByGroups,
    /// [rows, ⌈groups / 4⌉] int32, 4 UE8M0 bytes per int32; the second dimension's stride is rows rounded up to a multiple of 4.
    /// DeepGEMM needs it.
    PackedUe8m0,
}

/// Compresses the tokens_per_pool tokens of a pool into one indexer key: per dimension, w = softmax(gate_score + position_bias, over
/// the pool's tokens) and k = Σ w · key (in fp32, rounded to bf16), then the query's Hadamard rotation and [`PowerOfTwoFp8Quant`]. A
/// page of pool_cache holds all pools' key bytes, then 4 identical UE8M0 scale bytes per pool. pools_per_page is the page size for
/// pricing (the deployment's cache_block_size); an engine page has block_size / tokens_per_pool pools.
///
/// Source (vLLM 5629b2614): `models/glm5next/nvidia/ops/kpool_compress.py`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PoolCompressionMath {
    pub tokens_per_pool: u32,
    pub pools_per_page: u32,
    #[serde(flatten)]
    pub quant: PowerOfTwoFp8Quant,
}

/// pre: x = the streams flattened to [rows, hc·hidden] in fp32; mixes = x · fnᵀ / sqrt(mean(x²) + mixing_norm_eps), split into parts
/// [hc, hc, hc²], each times scale[0..3] plus its part of base, giving three groups of logits:
/// - pre = sigmoid(·) + pre_eps, sublayer input = rmsnorm(Σᵢ pre[i] · stream[i]) · norm;
/// - post_mix = sigmoid(·) · post_multiplier, [rows, hc, 1];
/// - comb_mix = softmax(·, last dimension) + sinkhorn_eps, [rows, hc, hc], then normalized: divide by the sum over the second-to-last
///   dimension, then alternate (last, second-to-last) sinkhorn_iterations − 1 times; every denominator adds sinkhorn_eps.
///
/// Source (vLLM 5629b2614): `model_executor/kernels/mhc/torch.py`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct MhcMath {
    /// eps for normalizing the streams before computing the mix coefficients.
    pub mixing_norm_eps: Option<f64>,
    /// Added to the pre coefficients.
    pub pre_eps: Option<f64>,
    pub sinkhorn_eps: Option<f64>,
    pub sinkhorn_iterations: Option<u32>,
    pub post_multiplier: f64,
    /// eps of the sublayer input's RMSNorm.
    pub output_norm_eps: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RouterMath {
    pub top_k: u32,
    pub n_group: u32,
    pub topk_group: u32,
    /// The selected experts' weights are multiplied by it at the end.
    pub routed_scaling_factor: f64,
    #[serde(flatten)]
    pub rule: RoutingRule,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FusedMoeMath {
    #[serde(flatten)]
    pub router: RouterMath,
    /// The clamp of the experts' SwiGLU (as [`OpMath::ClampedSwiglu`]).
    pub swiglu_limit: Option<f64>,
}

/// The routing rule from the model's config.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RoutingRule {
    /// logits → scores.
    pub scoring: Option<String>,
    /// Normalize the selected top-k weights to sum to 1.
    pub normalize_selected: Option<bool>,
    /// score_bias is added only to the scores used for ranking; the weights use the scores without it.
    pub bias_only_selects: Option<bool>,
}
