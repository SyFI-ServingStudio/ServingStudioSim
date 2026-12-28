//! GLM-5.2 NVFP4，每个 GPU 一个 attention DP rank（TP 1），专家跨全部 rank 切（EP）：`arch/glm52_vllm_nvfp4_dp_attn_dsa_moe.rs` 的 DSL 版本；
//! 加上每个 rank 一个 DFlash2 draft 就是 GLM-5.3 的 `arch/glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2.rs`。
//!
//! ```text
//! 每个 DP rank   attention（自己的行）→ post norm → dense MLP
//!                或 → router、选 top-k、（行数 > 256）共享专家、NVFP4 量化
//! 整组           indexer 分片时的两次收发 → [ 收齐 → 每个 EP rank 的 routed experts → 求和分回 ∥ （行数 ≤ 256）各 rank 的共享专家 ]
//!                MegaMoE 部署把后面这一段换成一次发射
//! ```
//! 没有跨 rank 的 all-reduce。CUDA graph 只补齐 attention 以外的行；attention 用 rank 自己的真实行。

use crate::contract::{IterwiseUnifiedModel, KvHostOffload, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::unison::model::expert_exchange::ExpertExchange;
use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::unison::model::glm52::data_parallel_rules::{
    DpBatch, Glm52VllmNvfp4DpAttnParallel, INDEXER_SHARD_CANDIDATE_BYTES, INDEXER_SHARD_QUERY_BYTES, INDEXER_SHARD_ROW_VALUES, MAX_RANK_BATCH_TOKENS,
    normalize_input, shard_indexer,
};
use crate::unison::model::glm52::vllm_rules::{MLA_LATENT_PART, kv_cache_layout, mla_bytes_per_layer_token};
use crate::unison::op::hisparse::{DEVICE_BUFFER_PART, HisparseConfig};
use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::{
    DsaPersistentTopkDecodeSpec, MegaMoeSpec, MoeEpQuantizedAllGatherSpec, MoeEpReduceScatterSpec,
    Nvfp4FusedMoeSpec, RowAllGatherSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, Approximation, program, Extent, Tensor};
use crate::unison::model::dflash2_draft::{draft_batches, Dflash2Draft};
use crate::unison::op::{self, CommunicationGroup, ExpertGroup, ExpertParallelGroup, FusedSharedExperts, GemmOutput, MegaMoeRankInputs, RowsPerRank};
use crate::unison::model::dflash2_draft::checkpoint::GLM53_DFLASH2;

use super::attention::{AttentionKernels, AttentionPath, SelectedTokens};
use super::batch::{group_batch, has_rows, verify_batch, ATTENTION, LOGITS_ROWS};
use super::ffn::{MoeWeights, NVFP4_GROUP, SHARED_EXPERTS_STREAM};
use super::tensor_parallel::{check_dflash2, common_backends, DecoderLayer, Dflash2Deployment, FeedForward, Hidden};

/// 一个 rank 在 attention 以外发射的行数：CUDA graph 装得下最忙的 rank 时，每个 rank 都补齐到同一个捕获尺寸；否则是自己的行，没有请求时为 0。
/// 批次的 `PaddedTokens` 是它带进 EP 收发的行数：同上，只是没有请求的 rank 也带一行假 token。
const GRAPH_ROWS: RowCountSource = RowCountSource::Named("graph_rows");
/// 这一迭代有 prefill 请求的 indexer 按上下文分片。
const INDEXER_SHARDED: &str = "indexer_sharded";
/// 一个 rank 发出的分片 query、收回的候选，折成多少个 8 KiB 的行。
const SHARD_QUERY_ROWS: RowCountSource = RowCountSource::Named("indexer_shard_query_rows");
const SHARD_CANDIDATE_ROWS: RowCountSource = RowCountSource::Named("indexer_shard_candidate_rows");

/// 一个 rank 在 EP 收发之前算好的东西。
#[derive(Clone, Copy)]
struct ExpertInputs {
    /// 归一化后的激活 [GRAPH_ROWS, hidden]：共享专家读它。
    normed: Tensor,
    quantized: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
}

struct Glm52DataParallel {
    embedding: Tensor,
    layers: Vec<DecoderLayer>,
    /// router 选 top-k 时加的 bias，每个 sparse 层形状相同。
    score_bias: Tensor,
    final_norm: Tensor,
    lm_head: Tensor,
    group: ExpertParallelGroup,
    mega_moe: bool,
    shards_indexer: bool,
    hisparse: Option<HisparseConfig>,
    verify_width: u32,
    draft: Option<Dflash2Draft>,
}

fn with_rows(value: Tensor, row_count_source: RowCountSource, name: &str) -> Tensor {
    dsl::view_with_rows(value, row_count_source, name)
}

impl Glm52DataParallel {
    fn rank_count(&self) -> u32 {
        self.group.rank_count
    }

    fn each_rank<Output>(&self, region: impl FnMut(u32) -> Output) -> Vec<Output> {
        dsl::per_rank_with_local_batch(self.rank_count(), region)
    }

    #[program("forward")]
    fn forward(&self) {
        let has_graph_rows = has_rows(GRAPH_ROWS);
        let mut hidden: Vec<Hidden> = self.each_rank(|_| {
            let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(GRAPH_ROWS), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
            let embedded = dsl::when(&has_graph_rows, || op::embedding_with_token_ids("embedding", token_ids, self.embedding));
            Hidden { sublayer_output: embedded, residual: embedded }
        });
        let mut selected = vec![None; self.rank_count() as usize];
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = dsl::in_layer(index, || self.layer(layer, &hidden, &mut selected));
        }
        let outputs = self.each_rank(|rank| {
            let Hidden { sublayer_output, residual } = hidden[rank as usize];
            let normed = dsl::when(&has_graph_rows, || op::residual_rms_norm("final_norm", sublayer_output, residual, self.final_norm));
            let sampled = with_rows(normed, LOGITS_ROWS, "sampled_rows");
            (normed, dsl::when(&has_rows(LOGITS_ROWS), || op::gemm("lm_head", sampled, self.lm_head.transposed(), GemmOutput::New)))
        });
        dsl::output_port("logits", outputs.iter().map(|&(_, logits)| logits).collect());
        if let Some(hisparse) = &self.hisparse {
            self.each_rank(|_| op::host_kv_miss_copy("hisparse", hisparse, mla_bytes_per_layer_token(), self.layers.len() as u32, self.verify_width));
        }
        if let Some(draft) = &self.draft {
            // 各 rank 同时在 TP 1 下 draft 自己的请求。
            let scores = self.each_rank(|rank| draft.forward(with_rows(outputs[rank as usize].0, RowCountSource::Tokens, "draft_hidden")));
            dsl::output_port("draft_scores", scores);
        }
    }

    fn layer(&self, layer: &DecoderLayer, hidden: &[Hidden], selected: &mut [Option<SelectedTokens>]) -> Vec<Hidden> {
        match &layer.feed_forward {
            FeedForward::Dense(mlp) => {
                let outputs = self.each_rank(|rank| {
                    let (residual, normed) = self.attention(layer, hidden[rank as usize], &mut selected[rank as usize]);
                    Hidden { sublayer_output: dsl::when(&has_rows(GRAPH_ROWS), || mlp.forward(normed)), residual }
                });
                self.exchange_sharded_index(layer, selected);
                outputs
            }
            FeedForward::Moe(moe) => {
                let locals = self.each_rank(|rank| {
                    let (residual, normed) = self.attention(layer, hidden[rank as usize], &mut selected[rank as usize]);
                    (residual, self.before_exchange(moe, normed))
                });
                self.exchange_sharded_index(layer, selected);
                let inputs: Vec<ExpertInputs> = locals.iter().map(|&(_, inputs)| inputs).collect();
                let outputs = if self.mega_moe { self.mega_moe(moe, &inputs) } else { self.exchange_and_combine(moe, &inputs) };
                self.each_rank(|rank| Hidden { sublayer_output: with_rows(outputs[rank as usize], GRAPH_ROWS, "ffn.output_rows"), residual: locals[rank as usize].0 })
            }
        }
    }

    /// 一个 rank 的 attention 子层和后面的 norm。返回 (残差流, 归一化后的激活)。
    fn attention(&self, layer: &DecoderLayer, hidden: Hidden, selected: &mut Option<SelectedTokens>) -> (Tensor, Tensor) {
        let output = dsl::on_batch(ATTENTION, || layer.attention.forward(
            with_rows(hidden.sublayer_output, RowCountSource::Tokens, "attention.input_rows"), with_rows(hidden.residual, RowCountSource::Tokens, "attention.residual_rows"), selected));
        let output = with_rows(output, GRAPH_ROWS, "attention.output_rows");
        let normed = dsl::when(&has_rows(GRAPH_ROWS), || op::residual_rms_norm("post_attention_norm", output, hidden.residual, layer.post_attention_norm));
        (output, normed)
    }

    /// 带 indexer 的层：分片的 query 发给每个 rank、各 rank 的候选收回来。
    fn exchange_sharded_index(&self, layer: &DecoderLayer, selected: &[Option<SelectedTokens>]) {
        if !self.shards_indexer || !layer.attention.computes_index() {
            return;
        }
        let selected: Vec<SelectedTokens> = selected.iter().map(|rank| rank.expect("这一层刚算过")).collect();
        let exchange = |name: &str, rows: RowCountSource, payload: Vec<Tensor>| {
            let shape = vec![Extent::BatchRows(rows), Extent::Fixed(Dim::lit(INDEXER_SHARD_ROW_VALUES))];
            let shards: Vec<Tensor> = payload.into_iter().map(|value| op::approximate_view(&format!("{name}_payload"), value, shape.clone(), DType::Bf16,
                Approximation::PriceOnly("the tensor is sent as it is; its bytes are counted in rows of the width the all-gather was measured at"))).collect();
            op::row_all_gather(name, &shards, RowsPerRank::RankBatches(rows), RowCountSource::GatheredTokens, &self.group);
        };
        dsl::when(&BatchPredicate::flag(INDEXER_SHARDED), || {
            exchange("indexer.shard_query_all_gather", SHARD_QUERY_ROWS, selected.iter().map(|rank| rank.indexer_query.expect("这一层刚算过")).collect());
            exchange("indexer.shard_candidate_exchange", SHARD_CANDIDATE_ROWS, selected.iter().map(|rank| rank.indices).collect());
        });
    }

    /// 一个 rank 在 EP 收发之前的主 stream：打分、选 top-k、（行数多时）共享专家、量化。
    fn before_exchange(&self, moe: &MoeWeights, normed: Tensor) -> ExpertInputs {
        dsl::when(&has_rows(GRAPH_ROWS), || {
            let logits = moe.router_logits(normed);
            let logits = op::approximate_dtype("moe.router_scores", logits, DType::Fp32, Approximation::PriceOnly("the router scores in fp32; it is priced as a bf16 gemm"));
            let (topk_weights, topk_ids) = op::grouped_topk_select("moe.router_select", logits, self.score_bias, &moe.routing);
            if !self.mega_moe {
                dsl::when(&shared_experts_overlap().negated(), || moe.shared_experts.forward(normed));
            }
            ExpertInputs { normed, quantized: op::nvfp4_quant("moe.routed_input_quant", normed, NVFP4_GROUP, "linear_e4m3"), topk_weights, topk_ids }
        })
    }

    /// 收齐 → 每个 EP rank 的 routed experts → 求和分回，旁边是 aux stream 上各 rank 的共享专家。返回各 rank 的 routed 输出；加上共享专家
    /// 的那次相加原 arch 不计。
    fn exchange_and_combine(&self, moe: &MoeWeights, inputs: &[ExpertInputs]) -> Vec<Tensor> {
        let (shared_done, _) = dsl::start_async(SHARED_EXPERTS_STREAM, || self.each_rank(|rank| {
            dsl::when(&has_rows(GRAPH_ROWS), || dsl::when(&shared_experts_overlap(), || moe.shared_experts.forward(inputs[rank as usize].normed)))
        }));
        let entered = |name: &str, value: fn(&ExpertInputs) -> Tensor| -> Vec<Tensor> {
            self.each_rank(|rank| with_rows(value(&inputs[rank as usize]), RowCountSource::PaddedTokens, name))
        };
        let (quantized, weights, ids) = (entered("moe.entered_activations", |rank| rank.quantized), entered("moe.entered_weights", |rank| rank.topk_weights),
            entered("moe.entered_ids", |rank| rank.topk_ids));
        let (gathered, gathered_weights, gathered_ids) = op::moe_ep_quantized_all_gather("moe.dispatch", &quantized, &weights, &ids, &self.group);
        // EP rank 按负载排名，每个都对收齐的全部行计价。
        let partial = dsl::per_rank(self.rank_count(), |rank| {
            op::gathered_fused_moe("moe.routed_experts", gathered, DType::Bf16, NVFP4_GROUP, &[gathered_weights, gathered_ids], moe.experts[rank as usize], &moe.routing, rank)
        });
        let routed = op::moe_ep_reduce_scatter("moe.combine", &partial, RowCountSource::PaddedTokens, &self.group);
        dsl::wait(shared_done);
        routed
    }

    /// 收发、routed 和共享专家一次发射。
    fn mega_moe(&self, moe: &MoeWeights, inputs: &[ExpertInputs]) -> Vec<Tensor> {
        let selected: Vec<[Tensor; 2]> = inputs.iter().map(|rank| [rank.topk_weights, rank.topk_ids]).collect();
        let weights: Vec<[Tensor; 2]> = moe.experts.iter().map(|experts| [experts.gate_up, experts.down]).collect();
        let entered = self.each_rank(|rank| with_rows(inputs[rank as usize].quantized, RowCountSource::PaddedTokens, "moe.entered_activations"));
        let ranks: Vec<MegaMoeRankInputs> = entered.into_iter().zip(&selected).zip(&weights)
            .map(|((activations, selected), experts)| MegaMoeRankInputs { activations, selected, experts }).collect();
        let experts = ExpertGroup {
                swiglu_limit: None,
            rank_count: self.rank_count(),
            num_experts: moe.routing.num_experts.get(),
            experts_per_token: moe.routing.top_k,
            intermediate: moe.experts[0].down.last_dim(),
            scoring: moe.routing.method.clone(),
            demand: moe.routing.demand.clone(),
            skew_demand: None,
            placement: SlotPlacement::Contiguous,
            max_rows_per_rank: MAX_RANK_BATCH_TOKENS,
        };
        let shared = FusedSharedExperts { count: moe.shared_expert_count, weights: moe.shared_experts.weights().to_vec() };
        op::mega_moe("moe.mega_moe", &ranks, RowCountSource::Tokens, Some(shared), DType::Bf16, &experts, false)
    }
}

/// 共享专家在 aux stream 上和 EP 收发、routed experts 重叠：按 rank 自己的行数。
fn shared_experts_overlap() -> BatchPredicate {
    MoeWeights::shared_experts_overlap(GRAPH_ROWS)
}

fn backend_defaults(parallel: &Glm52VllmNvfp4DpAttnParallel) -> BackendDefaults {
    let collective: &[&str] = if parallel.expert_exchange == ExpertExchange::FixedPattern { &["mnnvl_lamport"] } else { &["vllm_pynccl"] };
    common_backends(parallel.expert_exchange != ExpertExchange::MegaMoe)
        .kind::<DsaPersistentTopkDecodeSpec>(&parallel.dsa_topk_decode.backends())
        .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_routed_sm100"])
        .kind::<MegaMoeSpec>(&["deepgemm_nvfp4_sm100"])
        .kind::<MoeEpQuantizedAllGatherSpec>(collective)
        .kind::<MoeEpReduceScatterSpec>(collective)
        .kind::<RowAllGatherSpec>(&["mnnvl_lamport", "mnnvl_pull"])
}

/// 在普通部署上再加的东西。
#[derive(Clone, Default)]
pub struct DataParallelOptions {
    /// latent KV 放 host DRAM（SGLang HiSparse）。
    pub hisparse: Option<HisparseConfig>,
    /// GLM-5.3 的 DFlash2：每个 rank 一个 TP 1 的 draft。
    pub dflash2: Option<Dflash2Deployment>,
}

/// demand 是主体 75 个 sparse 层的：投机时每个请求 draft_tokens + 1 个连续行，否则一行。
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DpAttnParallel, demand: &ExpertDemand, options: &DataParallelOptions, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm52DpModel, BuildError> {
    let invalid = |reason: String| BuildError::InvalidProgram { program: name.clone(), reason };
    check_parallel(model, parallel).map_err(invalid)?;
    if let Some(hisparse) = &options.hisparse {
        hisparse.validate().map_err(invalid)?;
    }
    if let Some(dflash2) = &options.dflash2 {
        check_dflash2(&name, dflash2)?;
    }
    let rank_count = u32::from(parallel.ep_size);
    let draft_tokens = options.dflash2.as_ref().map_or(0, |dflash2| dflash2.draft_tokens);
    let path = AttentionPath {
        tensor_parallel_size: 1,
        max_model_len: parallel.max_model_len,
        verify_width: draft_tokens + 1,
        linear_dtype: DType::Bf16,
        decode_topk_measured: parallel.dsa_topk_decode.context_mode().is_some(),
        kernels: AttentionKernels::TrtllmFp8,
        scoring_heads: None,
        prefill_rows_follow_decode: parallel.indexer_shard_min_context.is_none(),
    };
    let host_offload = options.hisparse.as_ref()
        .map(|hisparse| hisparse.kv_host_offload(u64::from(model.num_layers) * mla_bytes_per_layer_token(), 0, parallel.nvl_num_gpu, 1));
    let mut layout = target_kv_layout(host_offload);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(&[GRAPH_ROWS, SHARD_QUERY_ROWS, SHARD_CANDIDATE_ROWS]);
        let hidden = model.hidden_dim.clone();
        let draft = options.dflash2.as_ref().map(|dflash2| {
            let single = CommunicationGroup { rank_count: 1, fabric: Fabric::Nvlink };
            let draft = Dflash2Draft::new(&GLM53_DFLASH2, single, dflash2.draft_tokens, dflash2.sliding_window, &dflash2.chain);
            layout = layout.clone().with_part(draft_kv_part(&draft, dflash2.sliding_window, host_offload.is_some()));
            draft
        });
        Glm52DataParallel {
            embedding: dsl::parameter("embedding.weight", vec![model.vocab_size.clone(), hidden.clone()], DType::Bf16),
            layers: (0..model.num_layers as usize).map(|layer| DecoderLayer::body(layer, model, rank_count, demand, &path)).collect(),
            score_bias: dsl::parameter("moe.router.score_bias", vec![model.num_experts.clone()], DType::Fp32),
            final_norm: dsl::parameter("final_norm.weight", vec![hidden.clone()], DType::Bf16),
            lm_head: dsl::parameter("lm_head.weight", vec![model.vocab_size.clone(), hidden], DType::Bf16),
            group: ExpertParallelGroup::new(rank_count, Fabric::Nvlink, MAX_RANK_BATCH_TOKENS * rank_count),
            mega_moe: parallel.expert_exchange == ExpertExchange::MegaMoe,
            shards_indexer: parallel.indexer_shard_min_context.is_some(),
            hisparse: options.hisparse.clone(),
            verify_width: path.verify_width,
            draft,
        }.forward();
    });
    let backends = backend_defaults(parallel);
    let backends = match &options.dflash2 {
        Some(dflash2) => Dflash2Draft::add_backends(&dflash2.chain, backends),
        None => backends,
    };
    let forward = CompiledProgram::build(&recording, "forward", &name, folding, &backends, bridge)?;
    Ok(UnisonGlm52DpModel { name, forward, parallel: parallel.clone(), draft_tokens, kv_cache_layout: layout, host_offload })
}

fn check_parallel(model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DpAttnParallel) -> Result<(), String> {
    let sizes = &parallel.cudagraph_capture_sizes;
    if !matches!(parallel.ep_size, 2 | 4 | 8) || parallel.nvl_num_gpu != parallel.ep_size {
        return Err(format!("ep_size {} 应为 2、4 或 8，且整组在一个 NVLink 节点里（{} 个 GPU）", parallel.ep_size, parallel.nvl_num_gpu));
    }
    if parallel.max_model_len == 0 || parallel.max_model_len > model.max_context.get() {
        return Err(format!("max_model_len {} 超出 checkpoint 的范围", parallel.max_model_len));
    }
    if sizes.first() == Some(&0) || sizes.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(format!("CUDA graph 捕获尺寸 {sizes:?} 应为正数、升序、无重复"));
    }
    Ok(())
}

/// 一个 rank 的 target KV；latent 在 host 上时 GPU 只留每个请求的缓冲。
fn target_kv_layout(host_offload: Option<KvHostOffload>) -> KvCacheLayout {
    let mut layout = kv_cache_layout(1, Glm52MtpMode::Off);
    if let Some(offload) = host_offload {
        layout.parts.retain(|part| part.name != MLA_LATENT_PART);
        layout.parts.push(KvCachePart::per_request(DEVICE_BUFFER_PART, offload.device_bytes_per_request, KvPrecision::FP8_E4M3).not_prefix_reusable());
    }
    layout
}

/// vLLM 把 draft 的层按 full attention 分配，每个 token 都存；latent 按请求分页的引擎假设只留窗口（同原 arch）。
fn draft_kv_part(draft: &Dflash2Draft, sliding_window: u32, windowed: bool) -> KvCachePart {
    let (bytes_per_token, precision) = (draft.kv_bytes_per_token(), KvPrecision::of(draft.kv_dtype()));
    if windowed {
        KvCachePart::per_request("dflash2_draft", bytes_per_token * u64::from(sliding_window), precision).held_by(ModelRole::Draft).not_prefix_reusable()
    } else {
        KvCachePart::per_token("dflash2_draft", bytes_per_token, precision).held_by(ModelRole::Draft)
    }
}

// ───────────────────────── 接到 Sim ─────────────────────────

/// draft_tokens 为 0 时按 [`IterwiseUnifiedModel`] 跑，否则按 [`SpeculativeUnifiedModel`] 跑。
pub struct UnisonGlm52DpModel {
    pub name: String,
    pub forward: CompiledProgram,
    parallel: Glm52VllmNvfp4DpAttnParallel,
    draft_tokens: u32,
    kv_cache_layout: KvCacheLayout,
    host_offload: Option<KvHostOffload>,
}

impl UnisonGlm52DpModel {
    fn normalize(&self, input: &UnifiedArchInput) -> Result<DpBatch, String> {
        let batch = normalize_input(input, self.parallel.ep_size, self.draft_tokens + 1, self.parallel.max_model_len, &self.parallel.cudagraph_capture_sizes)?;
        if batch.gathered_tokens == 0 { Err("一次迭代至少一个 token".to_string()) } else { Ok(batch) }
    }

    /// 各 rank 的批次。补齐、假 token、分片都由原 arch 的部署规则算好。
    fn rank_batches(&self, input: &UnifiedArchInput) -> Result<Vec<IterationBatch>, String> {
        let mut batch = self.normalize(input)?;
        let shard_rows = match self.parallel.indexer_shard_min_context {
            Some(min_context) => shard_indexer(&mut batch.groups, min_context, self.parallel.indexer_shard_candidates),
            None => vec![0; batch.groups.len()],
        };
        let eight_kib_rows = |rows: u32, bytes: u32| (u64::from(rows) * u64::from(bytes)).div_ceil(u64::from(INDEXER_SHARD_ROW_VALUES * 2)) as u32;
        Ok(batch.groups.iter().enumerate().map(|(rank, group)| {
            let mut rank_batch = group_batch(group, self.draft_tokens + 1)
                .with_row_count("graph_rows", batch.rows[rank])
                .with_row_count("indexer_shard_query_rows", eight_kib_rows(shard_rows[rank], INDEXER_SHARD_QUERY_BYTES))
                .with_row_count("indexer_shard_candidate_rows", eight_kib_rows(shard_rows[rank], INDEXER_SHARD_CANDIDATE_BYTES * self.parallel.indexer_shard_candidates));
            rank_batch.padded_token_count = batch.collective_tokens[rank];
            rank_batch.decode_requests = input.groups[rank].decode_kv_lens.iter().map(|&kv_len| DecodeRequest::single(kv_len)).collect();
            rank_batch
        }).collect())
    }

    fn iteration_batch(&self, rank_batches: Vec<IterationBatch>) -> IterationBatch {
        let sharded = rank_batches.iter().any(|rank_batch| rank_batch.resolve_row_count(SHARD_QUERY_ROWS) > 0);
        IterationBatch::from_rank_batches(rank_batches).with_flag(INDEXER_SHARDED, sharded)
    }

    fn unified_batch(&self, input: &UnifiedArchInput) -> IterationBatch {
        self.iteration_batch(self.rank_batches(input).unwrap_or_else(|reason| panic!("{}: {reason}", self.name)))
    }

    fn speculative_batch(&self, input: &SpeculativeArchInput) -> IterationBatch {
        SpeculativeUnifiedModel::check_input(self, input).unwrap_or_else(|reason| panic!("{}: {reason}", self.name));
        let rank_batches = self.rank_batches(&verify_batch(input)).expect("check_input 查过");
        self.iteration_batch(rank_batches.into_iter().zip(&input.groups).map(|(rank_batch, group)| draft_batches(rank_batch, group, self.draft_tokens)).collect())
    }
}

impl IterwiseUnifiedModel for UnisonGlm52DpModel {
    fn check_input(&self, input: &UnifiedArchInput) -> Result<(), String> {
        self.normalize(input).map(drop)
    }
    fn eval_iter(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.unified_batch(input), slots, scratch)
    }
    fn eval_iter_with_inputs(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&self.unified_batch(input), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        self.host_offload
    }
    fn gpus_per_replica(&self) -> u16 {
        self.parallel.ep_size
    }
    fn num_attn_dp_groups(&self) -> u16 {
        self.parallel.ep_size
    }
    fn num_attn_shards(&self) -> u16 {
        1
    }
}

impl SpeculativeUnifiedModel for UnisonGlm52DpModel {
    fn check_input(&self, input: &SpeculativeArchInput) -> Result<(), String> {
        if input.draft_tokens != self.draft_tokens {
            return Err(format!("draft_tokens {} 和部署的 {} 不同", input.draft_tokens, self.draft_tokens));
        }
        let width = self.draft_tokens + 1;
        let bad = |decode: &&crate::contract::SpeculativeDecodeInput| decode.query_len != width || decode.kv_len < width || !(1..=width).contains(&decode.committed_rows);
        if let Some(decode) = input.groups.iter().flat_map(|group| &group.decode_requests).find(bad) {
            return Err(format!("verify 请求 {decode:?} 应为 {width} 行、上下文不短于它、提交 1..={width} 行"));
        }
        self.normalize(&verify_batch(input)).map(drop)
    }
    fn eval_speculative_iter(&self, input: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.speculative_batch(input), slots, scratch)
    }
    fn eval_speculative_iter_with_inputs(&self, input: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&self.speculative_batch(input), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    /// latent 在 host 上时，PD 交接过来的 latent 也落在 host，按 token 计。
    fn handoff_receiver_layout(&self) -> KvCacheLayout {
        match self.host_offload {
            Some(offload) => self.kv_cache_layout.clone().with_part(KvCachePart::per_token(MLA_LATENT_PART, offload.host_bytes_per_token, KvPrecision::FP8_E4M3)),
            None => self.kv_cache_layout.clone(),
        }
    }
    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        self.host_offload
    }
    fn max_model_len(&self) -> u32 {
        self.parallel.max_model_len
    }
    fn drafting_slots_per_request(&self) -> u32 {
        self.draft_tokens
    }
    fn gpus_per_replica(&self) -> u16 {
        self.parallel.ep_size
    }
    fn num_attn_dp_groups(&self) -> u16 {
        self.parallel.ep_size
    }
}
