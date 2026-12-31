//! GLM-5.2 NVFP4 with one attention DP rank per GPU (TP 1) and the experts split across all ranks (EP). With one DFlash2 draft per rank
//! it is the GLM-5.3 deployment.
//!
//! ```text
//! each DP rank   attention (own rows) → post norm → dense MLP
//!                or → router, top-k selection, shared experts (rows > 256), NVFP4 quantization
//! whole group    two exchanges if the indexer is sharded
//!                → [ gather → routed experts per EP rank → reduce-scatter ∥ shared experts per rank (rows ≤ 256) ]
//!                a MegaMoE deployment replaces this last part with one launch
//! ```
//! There is no all-reduce across ranks. The ranks replay CUDA graphs together, padded to one size; which
//! part of attention keeps the rank's own rows is in [`crate::layers::attention`].
//!
//! No capture of this deployment exists. Padding follows vLLM 0.36.0: the grouped top-k marks it -1 and the experts skip it. (Fork
//! 3f667d7eb, of the DFlash2 capture, had no such mark in this top-k and sent padding to experts.)

pub mod rules;
#[cfg(test)]
mod program_tests;
#[cfg(test)]
mod tests;

use contract::{IterwiseUnifiedModel, KvHostOffload, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use model_shared::cuda_graphs::PADDING_PRICED_AS_FREE;
use model_shared::expert_exchange::ExpertExchange;
use crate::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::programs::data_parallel::rules::{
    DpBatch, Glm52VllmNvfp4DpAttnParallel, INDEXER_SHARD_CANDIDATE_BYTES, INDEXER_SHARD_QUERY_BYTES, INDEXER_SHARD_ROW_VALUES, MAX_RANK_BATCH_TOKENS,
    normalize_input, shard_indexer,
};
use crate::kv_layout::{MLA_LATENT_PART, mla_bytes_per_layer_token};
use crate::vllm_rules::kv_cache_layout;
use op::hisparse::{DEVICE_BUFFER_PART, HisparseConfig};
use contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use common::Fabric;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::expert_placement::SlotPlacement;
use kernel::kernels::{
    DsaPersistentTopkDecodeSpec, HostRowCacheAdmitSpec, HostRowCacheCopySpec, MegaMoeSpec, MoeEpQuantizedAllGatherSpec, MoeEpReduceScatterSpec,
    Nvfp4FusedMoeSpec, RowAllGatherSpec,
};
use kernel::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, Approximation, AsyncHandle, AsyncStream, program, Extent, Tensor};
use model_shared::dflash2_draft::{draft_batches, Dflash2Draft};
use op::{self, CommunicationGroup, ExpertGroup, ExpertParallelGroup, FusedSharedExperts, GemmOutput, HostRowCache, MegaMoeRankInputs, RowsPerRank};
use model_shared::dflash2_draft::checkpoint::GLM53_DFLASH2;

use crate::layers::attention::{AttentionKernels, AttentionPath, SelectedTokens};
use crate::batch::{group_batch, group_batch_with_host_latent, has_rows, is_uniform_decode, with_graph_rows, GraphReplay, HOST_KV_READERS, ATTENTION, LOGITS_ROWS};
use crate::layers::ffn::{MoeWeights, NVFP4_GROUP, SHARED_EXPERTS_STREAM};
use crate::dflash2::{check_dflash2, Dflash2Deployment};
use crate::layers::decoder::{DecoderLayer, FeedForward, Hidden};
use crate::vllm_backends::common_backends;

/// Rows a rank launches outside attention, the batch's `PaddedTokens`: if the busiest rank fits in a CUDA graph, every rank pads to that
/// capture size; otherwise the rank's own rows. A rank without requests has the rows of its dummy batch.
const GRAPH_ROWS: RowCountSource = RowCountSource::Named("graph_rows");
/// The rows that go to experts: a rank's own, without the graph's padding or an idle rank's dummy batch, which the engine marks as padding.
const SCHEDULED_ROWS: RowCountSource = RowCountSource::Named("scheduled_rows");
/// Iterations where the indexer is sharded by context for the prefill requests.
const INDEXER_SHARDED: &str = "indexer_sharded";
/// The query shards a rank sends and the candidates it gets back, counted in 8 KiB rows.
const SHARD_QUERY_ROWS: RowCountSource = RowCountSource::Named("indexer_shard_query_rows");
const SHARD_CANDIDATE_ROWS: RowCountSource = RowCountSource::Named("indexer_shard_candidate_rows");

/// Copies from host memory for the next layer.
const HOST_COPY_STREAM: AsyncStream = AsyncStream::new("host_copy");

/// What a rank computes before the EP exchange.
#[derive(Clone, Copy)]
struct ExpertInputs {
    /// Normalized activation [GRAPH_ROWS, hidden], read by the shared experts.
    normed: Tensor,
    /// The shared experts' output in steps with many rows; None when MegaMoE holds them.
    serial_shared: Option<Tensor>,
    quantized: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
}

struct Glm52DataParallel {
    embedding: Tensor,
    layers: Vec<DecoderLayer>,
    /// Bias the router adds before top-k; the same shape in every sparse layer.
    score_bias: Tensor,
    final_norm: Tensor,
    lm_head: Tensor,
    group: ExpertParallelGroup,
    mega_moe: bool,
    shards_indexer: bool,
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
            hidden = dsl::in_layer(index, || self.layer(layer, self.layers.get(index + 1), &hidden, &mut selected));
        }
        let outputs = self.each_rank(|rank| {
            let Hidden { sublayer_output, residual } = hidden[rank as usize];
            let normed = dsl::when(&has_graph_rows, || op::residual_rms_norm("final_norm", sublayer_output, residual, self.final_norm));
            let sampled = with_rows(normed, LOGITS_ROWS, "sampled_rows");
            (normed, dsl::when(&has_rows(LOGITS_ROWS), || op::gemm("lm_head", sampled, self.lm_head.transposed(), GemmOutput::New)))
        });
        dsl::output_port("logits", outputs.iter().map(|&(_, logits)| logits).collect());
        if let Some(draft) = &self.draft {
            // Every rank drafts for its own requests at the same time, at TP 1.
            let scores = self.each_rank(|rank| draft.forward(with_rows(outputs[rank as usize].0, RowCountSource::Tokens, "draft_hidden")));
            dsl::output_port("draft_scores", scores);
        }
    }

    /// With the latent in host memory, a layer that shares a selection has its missing rows copied beside the layer before it. The copy starts
    /// with that layer, or after that layer's attention if it is the one that computes the selection (a little later than the admission
    /// allows, and the next layer's own work before its attention does not hide the copy either).
    fn layer(&self, layer: &DecoderLayer, next: Option<&DecoderLayer>, hidden: &[Hidden], selected: &mut [Option<SelectedTokens>]) -> Vec<Hidden> {
        let early_copy = if layer.attention.computes_index() { None } else { self.start_copy_for(next, selected) };
        let start_copy = |selected: &[Option<SelectedTokens>]| early_copy.or_else(|| self.start_copy_for(next, selected));
        match &layer.feed_forward {
            FeedForward::Dense(mlp) => {
                let outputs = self.each_rank(|rank| {
                    let (residual, normed) = self.attention(layer, hidden[rank as usize], &mut selected[rank as usize]);
                    Hidden { sublayer_output: dsl::when(&has_rows(GRAPH_ROWS), || mlp.forward(normed)), residual }
                });
                self.exchange_sharded_index(layer, selected);
                start_copy(selected).into_iter().for_each(dsl::wait);
                outputs
            }
            FeedForward::Moe(moe) => {
                let locals = self.each_rank(|rank| {
                    let (residual, normed) = self.attention(layer, hidden[rank as usize], &mut selected[rank as usize]);
                    (residual, self.before_exchange(moe, normed))
                });
                self.exchange_sharded_index(layer, selected);
                let copy = start_copy(selected);
                let inputs: Vec<ExpertInputs> = locals.iter().map(|&(_, inputs)| inputs).collect();
                let outputs = if self.mega_moe { self.mega_moe(moe, &inputs) } else { self.exchange_and_combine(moe, &inputs) };
                copy.into_iter().for_each(dsl::wait);
                self.each_rank(|rank| Hidden { sublayer_output: with_rows(outputs[rank as usize], GRAPH_ROWS, "ffn.output_rows"), residual: locals[rank as usize].0 })
            }
        }
    }

    /// Starts copying the rows that `next` needs from host memory, if it shares the selection of `selected`.
    fn start_copy_for(&self, next: Option<&DecoderLayer>, selected: &[Option<SelectedTokens>]) -> Option<AsyncHandle> {
        let next = next.filter(|next| !next.attention.computes_index())?;
        let missing_rows: Vec<Tensor> = selected.iter().map(|rank| rank.and_then(|rank| rank.missing_rows)).collect::<Option<_>>()?;
        let (copy, _) = dsl::start_async(HOST_COPY_STREAM, || self.each_rank(|rank| {
            dsl::on_batch(ATTENTION, || next.attention.copy_missing_rows(missing_rows[rank as usize]));
            dsl::approximate_last_call(Approximation::PriceOnly(
                "the copy's own time, hidden while the layer computes; how much the two slow each other is left out. Beside GEMMs of 80 and 320 us a \
                 layer, the 57 copies of a step cost about 0.7 ms at 16 requests x 100 missing rows and 2.6 ms at 24 x 150 on B200, where this gives 0"));
        }));
        Some(copy)
    }

    /// One rank's attention sublayer and the norm after it. Returns (residual stream, normalized activation).
    fn attention(&self, layer: &DecoderLayer, hidden: Hidden, selected: &mut Option<SelectedTokens>) -> (Tensor, Tensor) {
        let output = dsl::on_batch(ATTENTION, || layer.attention.forward(hidden.sublayer_output, hidden.residual, selected));
        let output = with_rows(output, GRAPH_ROWS, "attention.sublayer_rows");
        let normed = dsl::when(&has_rows(GRAPH_ROWS), || op::residual_rms_norm("post_attention_norm", output, hidden.residual, layer.post_attention_norm));
        (output, normed)
    }

    /// In a layer with an indexer: send the query shards to every rank and collect each rank's candidates.
    fn exchange_sharded_index(&self, layer: &DecoderLayer, selected: &[Option<SelectedTokens>]) {
        if !self.shards_indexer || !layer.attention.computes_index() {
            return;
        }
        let selected: Vec<SelectedTokens> = selected.iter().map(|rank| rank.expect("this layer just computed it")).collect();
        let exchange = |name: &str, rows: RowCountSource, payload: Vec<Tensor>| {
            let shape = vec![Extent::BatchRows(rows), Extent::Fixed(Dim::lit(INDEXER_SHARD_ROW_VALUES))];
            let shards: Vec<Tensor> = payload.into_iter().map(|value| op::approximate_view(&format!("{name}_payload"), value, shape.clone(), DType::Bf16,
                Approximation::PriceOnly("the tensor is sent as it is; its bytes are counted in rows of the width the all-gather was measured at"))).collect();
            op::row_all_gather(name, &shards, RowsPerRank::RankBatches(rows), RowCountSource::GatheredTokens, &self.group);
        };
        dsl::when(&BatchPredicate::flag(INDEXER_SHARDED), || {
            exchange("indexer.shard_query_all_gather", SHARD_QUERY_ROWS, selected.iter().map(|rank| rank.indexer_query.expect("this layer just computed it")).collect());
            exchange("indexer.shard_candidate_exchange", SHARD_CANDIDATE_ROWS, selected.iter().map(|rank| rank.indices).collect());
        });
    }

    /// One rank's main stream before the EP exchange: scores, top-k, shared experts (when there are many rows), quantization.
    fn before_exchange(&self, moe: &MoeWeights, normed: Tensor) -> ExpertInputs {
        dsl::when(&has_rows(GRAPH_ROWS), || {
            let logits = moe.router_logits(normed);
            let logits = op::approximate_dtype("moe.router_scores", logits, DType::Fp32, Approximation::PriceOnly("the router scores in fp32; it is priced as a bf16 gemm"));
            let (topk_weights, topk_ids) = op::grouped_topk_select("moe.router_select", logits, self.score_bias, &moe.routing);
            let serial_shared = (!self.mega_moe).then(|| dsl::when(&shared_experts_overlap().negated(), || moe.shared_experts.forward(normed)));
            ExpertInputs { normed, serial_shared, quantized: op::nvfp4_quant("moe.routed_input_quant", normed, NVFP4_GROUP, "linear_e4m3"), topk_weights, topk_ids }
        })
    }

    /// Gather → routed experts of each EP rank → reduce-scatter, with each rank's shared experts beside it on the aux stream; then each
    /// rank adds the two.
    fn exchange_and_combine(&self, moe: &MoeWeights, inputs: &[ExpertInputs]) -> Vec<Tensor> {
        let (shared_done, overlapped) = dsl::start_async(SHARED_EXPERTS_STREAM, || self.each_rank(|rank| {
            dsl::when(&has_rows(GRAPH_ROWS), || dsl::when(&shared_experts_overlap(), || moe.shared_experts.forward(inputs[rank as usize].normed)))
        }));
        let entered = |name: &str, value: fn(&ExpertInputs) -> Tensor| -> Vec<Tensor> {
            self.each_rank(|rank| with_rows(value(&inputs[rank as usize]), RowCountSource::PaddedTokens, name))
        };
        let (quantized, weights, ids) = (entered("moe.entered_activations", |rank| rank.quantized), entered("moe.entered_weights", |rank| rank.topk_weights),
            entered("moe.entered_ids", |rank| rank.topk_ids));
        let (gathered, gathered_weights, gathered_ids) = op::moe_ep_quantized_all_gather("moe.dispatch", &quantized, &weights, &ids, &self.group);
        // EP ranks are ordered by load; each is priced on all the gathered rows.
        let partial = dsl::per_rank(self.rank_count(), |rank| {
            let output = op::gathered_fused_moe("moe.routed_experts", gathered, DType::Bf16, NVFP4_GROUP, &[gathered_weights, gathered_ids], moe.experts[rank as usize], &moe.routing, SCHEDULED_ROWS, rank, None);
            dsl::approximate_last_call(PADDING_PRICED_AS_FREE);
            output
        });
        let routed = op::moe_ep_reduce_scatter("moe.combine", &partial, RowCountSource::PaddedTokens, &self.group);
        dsl::wait(shared_done);
        self.each_rank(|rank| dsl::when(&has_rows(GRAPH_ROWS), || {
            let rank = rank as usize;
            let serial = inputs[rank].serial_shared.expect("the shared experts run on their own");
            let shared = dsl::select(&shared_experts_overlap(), overlapped[rank], serial, "moe.shared_output");
            op::add("moe.add_shared", shared, with_rows(routed[rank], GRAPH_ROWS, "moe.routed_rows"))
        }))
    }

    /// The exchange, the routed experts and the shared experts in one launch.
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
        op::mega_moe("moe.mega_moe", &ranks, SCHEDULED_ROWS, Some(shared), DType::Bf16, &experts, false)
    }
}

/// The shared experts overlap the EP exchange and the routed experts on the aux stream; decided by the rank's own rows.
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
        .kind::<HostRowCacheAdmitSpec>(&["cuda_cluster_ring"])
        .kind::<HostRowCacheCopySpec>(&["cuda_shared_tile"])
}

/// What a deployment can add to the plain one.
#[derive(Clone, Default)]
pub struct DataParallelOptions {
    /// Keep the latent KV in host DRAM (SGLang HiSparse).
    pub hisparse: Option<HisparseConfig>,
    /// DFlash2 of GLM-5.3: one TP 1 draft per rank.
    pub dflash2: Option<Dflash2Deployment>,
}

/// demand is that of the 75 sparse body layers: draft_tokens + 1 consecutive rows per request with speculation, otherwise one row.
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DpAttnParallel, demand: &ExpertDemand, options: &DataParallelOptions, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm52DpModel, BuildError> {
    let invalid = |reason: String| BuildError::InvalidProgram { program: name.clone(), reason };
    check_parallel(model, parallel).map_err(invalid)?;
    if demand.num_experts() != model.num_experts.get() as usize {
        return Err(invalid(format!("the expert demand covers {} experts, but the model has {}", demand.num_experts(), model.num_experts.get())));
    }
    if let Some(hisparse) = &options.hisparse {
        hisparse.validate(model.index_top_k).map_err(invalid)?;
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
        kernels: AttentionKernels::TrtllmFp8,
        scoring_heads: None,
        prefill_rows_follow_decode: parallel.indexer_shard_min_context.is_none(),
        host_latent: options.hisparse.as_ref().map(|config| HostRowCache {
            config: config.clone(),
            tokens_per_row: 1,
            row_bytes: mla_bytes_per_layer_token() as u32,
            top_k: model.index_top_k,
            query_rows: draft_tokens + 1,
            readers: HOST_KV_READERS,
        }),
    };
    let host_offload = options.hisparse.as_ref()
        .map(|hisparse| hisparse.kv_host_offload(u64::from(model.num_layers) * mla_bytes_per_layer_token(), 0, parallel.nvl_num_gpu, 1));
    let mut layout = target_kv_layout(host_offload);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(crate::batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(&[GRAPH_ROWS, SCHEDULED_ROWS, SHARD_QUERY_ROWS, SHARD_CANDIDATE_ROWS]);
        let hidden = model.hidden_dim.clone();
        let draft = options.dflash2.as_ref().map(|dflash2| {
            let single = CommunicationGroup { rank_count: 1, fabric: Fabric::Nvlink };
            let draft = Dflash2Draft::new(&GLM53_DFLASH2, single, dflash2.draft_tokens, dflash2.sliding_window, DType::Fp8E4m3, &dflash2.chain);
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
    if parallel.nvl_num_gpu != parallel.ep_size {
        return Err(format!("the whole group of {} GPUs must be in one NVLink node ({} GPUs)", parallel.ep_size, parallel.nvl_num_gpu));
    }
    check_deployment(model, parallel.ep_size, parallel.max_model_len, &parallel.cudagraph_capture_sizes)
}

/// What every data-parallel deployment needs of its group, context length and CUDA graph sizes.
pub(crate) fn check_deployment(model: &Glm52ModelCfg, ep_size: u16, max_model_len: u32, capture_sizes: &[u32]) -> Result<(), String> {
    if !matches!(ep_size, 2 | 4 | 8) {
        return Err(format!("ep_size {ep_size} must be 2, 4 or 8"));
    }
    if max_model_len == 0 || max_model_len > model.max_context.get() {
        return Err(format!("max_model_len {max_model_len} is outside the checkpoint's range"));
    }
    if capture_sizes.first() == Some(&0) || capture_sizes.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(format!("CUDA graph capture sizes {capture_sizes:?} must be positive, ascending and unique"));
    }
    Ok(())
}

/// One rank's target KV; with the latent on the host, the GPU keeps only a buffer per request.
fn target_kv_layout(host_offload: Option<KvHostOffload>) -> KvCacheLayout {
    let mut layout = kv_cache_layout(1, Glm52MtpMode::Off);
    if let Some(offload) = host_offload {
        layout.parts.retain(|part| part.name != MLA_LATENT_PART);
        layout.parts.push(KvCachePart::per_request(DEVICE_BUFFER_PART, offload.device_bytes_per_request, KvPrecision::FP8_E4M3).not_prefix_reusable());
    }
    layout
}

/// vLLM allocates the draft's layers as full attention, so every token is stored; an engine that pages the latent per request is assumed
/// to keep only the window.
fn draft_kv_part(draft: &Dflash2Draft, sliding_window: u32, windowed: bool) -> KvCachePart {
    let (bytes_per_token, precision) = (draft.kv_bytes_per_token(), KvPrecision::of(draft.kv_dtype()));
    if windowed {
        KvCachePart::per_request("dflash2_draft", bytes_per_token * u64::from(sliding_window), precision).held_by(ModelRole::Draft).not_prefix_reusable()
    } else {
        KvCachePart::per_token("dflash2_draft", bytes_per_token, precision).held_by(ModelRole::Draft)
    }
}

// ───────────────────────── Sim interface ─────────────────────────

/// Runs as [`IterwiseUnifiedModel`] when draft_tokens is 0, otherwise as [`SpeculativeUnifiedModel`].
pub struct UnisonGlm52DpModel {
    pub name: String,
    pub forward: CompiledProgram,
    parallel: Glm52VllmNvfp4DpAttnParallel,
    draft_tokens: u32,
    kv_cache_layout: KvCacheLayout,
    host_offload: Option<KvHostOffload>,
}

impl UnisonGlm52DpModel {
    fn normalize(&self, input: &SpeculativeArchInput) -> Result<DpBatch, String> {
        let batch = normalize_input(input, self.parallel.ep_size, self.parallel.max_model_len, &self.parallel.cudagraph_capture_sizes)?;
        if batch.gathered_tokens == 0 { Err("an iteration needs at least one token".to_string()) } else { Ok(batch) }
    }

    /// Each rank's batch. Padding, dummy tokens and shards come from the deployment rules.
    fn rank_batches(&self, input: &SpeculativeArchInput) -> Result<Vec<IterationBatch>, String> {
        let mut batch = self.normalize(input)?;
        let shard_rows = match self.parallel.indexer_shard_min_context {
            Some(min_context) => shard_indexer(&mut batch.groups, min_context, self.parallel.indexer_shard_candidates),
            None => vec![0; batch.groups.len()],
        };
        let eight_kib_rows = |rows: u32, bytes: u32| (u64::from(rows) * u64::from(bytes)).div_ceil(u64::from(INDEXER_SHARD_ROW_VALUES * 2)) as u32;
        let verify_width = self.draft_tokens + 1;
        let rank_batches: Vec<IterationBatch> = batch.groups.iter().enumerate().map(|(rank, group)| {
            let decode_kv_lens: Vec<u32> = input.groups[rank].decode_requests.iter().map(|request| request.kv_len).collect();
            let rank_batch = match self.host_offload {
                Some(_) => group_batch_with_host_latent(group, verify_width, &decode_kv_lens),
                None => group_batch(group, verify_width),
            };
            let mut rank_batch = rank_batch
                .with_row_count("graph_rows", batch.rows[rank])
                .with_row_count("scheduled_rows", input.groups[rank].batch_tokens)
                .with_row_count("indexer_shard_query_rows", eight_kib_rows(shard_rows[rank], INDEXER_SHARD_QUERY_BYTES))
                .with_row_count("indexer_shard_candidate_rows", eight_kib_rows(shard_rows[rank], INDEXER_SHARD_CANDIDATE_BYTES * self.parallel.indexer_shard_candidates));
            rank_batch.padded_token_count = batch.rows[rank];
            rank_batch.decode_requests = decode_kv_lens.into_iter().map(DecodeRequest::single).collect();
            rank_batch
        }).collect();
        // The ranks agree on the lowest mode, and an idle rank's dummy batch is a uniform decode.
        let replay = if batch.replays_graph && rank_batches.iter().all(is_uniform_decode) { GraphReplay::WholeStep } else { GraphReplay::BrokenAtAttention };
        Ok(rank_batches.into_iter().zip(&batch.rows).map(|(rank_batch, &graph_rows)| with_graph_rows(rank_batch, graph_rows, replay, verify_width)).collect())
    }

    fn iteration_batch(&self, rank_batches: Vec<IterationBatch>) -> IterationBatch {
        let sharded = rank_batches.iter().any(|rank_batch| rank_batch.resolve_row_count(SHARD_QUERY_ROWS) > 0);
        let scheduled = rank_batches.iter().map(|rank_batch| rank_batch.resolve_row_count(SCHEDULED_ROWS)).sum();
        IterationBatch::from_rank_batches(rank_batches).with_flag(INDEXER_SHARDED, sharded).with_row_count("scheduled_rows", scheduled)
    }

    fn unified_batch(&self, input: &UnifiedArchInput) -> IterationBatch {
        self.iteration_batch(self.rank_batches(&input.without_drafts()).unwrap_or_else(|reason| panic!("{}: {reason}", self.name)))
    }

    fn speculative_batch(&self, input: &SpeculativeArchInput) -> IterationBatch {
        SpeculativeUnifiedModel::check_input(self, input).unwrap_or_else(|reason| panic!("{}: {reason}", self.name));
        let rank_batches = self.rank_batches(input).expect("check_input has checked it");
        self.iteration_batch(rank_batches.into_iter().zip(&input.groups).map(|(rank_batch, group)| draft_batches(rank_batch, group, self.draft_tokens)).collect())
    }
}

impl IterwiseUnifiedModel for UnisonGlm52DpModel {
    fn check_input(&self, input: &UnifiedArchInput) -> Result<(), String> {
        self.normalize(&input.without_drafts()).map(drop)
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
            return Err(format!("draft_tokens {} differs from the deployment's {}", input.draft_tokens, self.draft_tokens));
        }
        self.normalize(input).map(drop)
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
    /// With the latent on the host, a latent handed over by PD also lands on the host, counted per token.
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
