//! GLM-5.4 NVFP4 on vLLM's nightly: one attention DP rank per GPU, the experts split across all ranks, one MegaMoE launch per MoE layer.
//!
//! ```text
//! 106 visits of 78 layers: prelude → loop span × 2 cycles → coda
//!
//! visit      each DP rank  attention → post norm → dense MLP, or router → top-k → MegaMoE inputs
//!            whole group   MegaMoE: exchange, routed experts, shared expert
//! between    each DP rank  sum the residual stream;
//! regions                  after a cycle, blend it with the stream that entered the cycle;
//!                          before a cycle, compute that blend's gate
//! ```
//! With DFlash2, each rank then drafts for its own requests ([`model_shared::dflash2_draft`]) from the residual stream at a few visits.
//!
//! The ranks replay CUDA graphs together, padded to the busiest rank's size ([`crate::programs::data_parallel::rules`]).
//! Follows vLLM c314ea5e and its B200 capture of 2026-12-31.

#[cfg(test)]
mod tests;

use common::Fabric;
use contract::kv_layout::{ElementType, KvCacheLayout, KvCachePart, KvElements, KvPrecision, ModelRole};
use contract::{IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::expert_placement::SlotPlacement;
use kernel::kernels::{
    AttentionStateMergeSpec, BatchedGemmGroupFp8QuantSpec, DsaMqaLogitsPrefillSpec, DsaMqaTopkPrefillSpec, DsaPagedMqaLogitsDecodeSpec, DsaPersistentTopkDecodeSpec,
    DsaSparseIndexRemapSpec, DsaSparseMlaAttentionSpec, DsaSparseMlaPrefillSpec, DsaTopkPrefillSpec, ElementwiseSpec, Fp8PerTokenGroupQuantSpec, MegaMoeSpec,
    MlaNormRopeCacheWriteSpec, MlaQueryRopeFp8QuantSpec, MoeGroupedTopkSpec, MoeNvfp4InputStagingSpec, ResidualRmsNormSpec, RmsNormSpec, SiluAndMulSpec, SingleGemmSpec,
};
use kernel::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::{BatchStep, DecodeRequest, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, program, Approximation, Extent, Tensor};
use model_shared::dflash2_draft::checkpoint::GLM54_DFLASH2;
use model_shared::dflash2_draft::{draft_batches, Dflash2Draft};
use op::{self, CommunicationGroup, ExpertGroup, FusedSharedExperts, GemmOutput, MegaMoeRankInputs};

use crate::batch::{group_batch, has_rows, is_uniform_decode, with_graph_rows, GraphReplay, ATTENTION, LOGITS_ROWS};
use crate::dflash2::{check_dflash2, Dflash2Deployment};
use crate::kv_layout::{indexer_bytes_per_layer_token, DSA_INDEX_KEY_PRECISION, KV_LORA_RANK, MLA_LATENT_PART, ROPE_DIM};
use crate::layers::decoder::DecoderLayer;
use crate::layers::ffn::{routing, ExpertSplit, MoeWeights, SwigluMlp};
use crate::layers::looped_attention::{KeyBanks, NvfpCacheMlaBlock, Selection, DECODE_REQUESTS, LINEAR_QUANT_GROUP, LINEAR_SCALE_FORMAT, VALUE_QUANTIZED_WITH_UP};
use crate::loop_config::{LayerVisit, LoopedModelCfg, Region};
use crate::programs::data_parallel::check_deployment;
use crate::programs::data_parallel::rules::{normalize_input, MAX_RANK_BATCH_TOKENS};

/// Rows a rank launches outside attention: the busiest rank's CUDA graph, or the rank's own rows in an eager step.
const GRAPH_ROWS: RowCountSource = RowCountSource::Named("graph_rows");
/// The rows that go to experts: a rank's own, without padding.
const SCHEDULED_ROWS: RowCountSource = RowCountSource::Named("scheduled_rows");
/// The most rows v_up runs through a GEMV per head, which does not quantize (vLLM `Fp8Gemv.MAX_TOKENS`).
const HEAD_GEMV_MAX_ROWS: u32 = 2;
/// Format of the shared expert in the MegaMoE launch.
const SHARED_EXPERT_DTYPE: DType = DType::Mxfp8E4m3;
/// The draft reads the residual stream before these visits; the last is the final norm's input (`aux_hidden_state_layer_ids`).
const DRAFT_TAPS: [usize; GLM54_DFLASH2.num_aux_layers as usize] = [82, 88, 94, 100, 106];
/// The draft's cache, with `kv_cache_dtype: auto` in the speculative config.
const DRAFT_CACHE_DTYPE: DType = DType::Bf16;

#[derive(Clone, Debug)]
pub struct LoopedDataParallel {
    /// Attention DP ranks, which are also the expert-parallel group.
    pub ep_size: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM's CUDA graph sizes, ascending. Empty: every step runs eager.
    pub cudagraph_capture_sizes: Vec<u32>,
}

/// The dense MLP's two gemms, each on an input quantized just before it.
struct DenseMlp {
    weights: SwigluMlp,
    intermediate: Dim,
}

impl DenseMlp {
    fn forward(&self, normed: Tensor) -> Tensor {
        let linear = |name: &str, input: Tensor, weight: Tensor| {
            let quantized = op::fp8_per_token_group_quant(&format!("{name}_input_quant"), input, LINEAR_QUANT_GROUP, LINEAR_SCALE_FORMAT);
            op::gemm(name, quantized, weight.transposed(), GemmOutput::New)
        };
        let [gate_up, down] = self.weights.weights();
        let gate_up = linear("dense_ffn.gate_up", normed, gate_up);
        linear("dense_ffn.down", op::silu_and_mul("dense_ffn.act_and_mul", gate_up, self.intermediate.clone()), down)
    }
}

enum FeedForward {
    Dense(DenseMlp),
    Moe(MoeWeights),
}

/// A checkpoint layer's weights; the loop span's run once per cycle.
struct Layer {
    attention: NvfpCacheMlaBlock,
    post_attention_norm: Tensor,
    feed_forward: FeedForward,
}

/// One cycle's gate: a dot product with the normalized stream.
struct LoopGate {
    weight: Tensor,
    bias: Tensor,
}

/// What a visit starts from.
#[derive(Clone, Copy)]
enum LayerInput {
    /// The previous sublayer's output is not yet in the residual stream; the input norm's launch adds it.
    Open { sublayer_output: Tensor, residual: Tensor },
    /// The residual stream is whole.
    Summed(Tensor),
    /// The first visit: the embedding's launch also normalizes.
    Normed { normed: Tensor, residual: Tensor },
}

/// The stream that entered the current cycle, and how much of the cycle's change to keep.
#[derive(Clone, Copy)]
struct CycleEntry {
    stream: Tensor,
    gate: Tensor,
}

/// The inputs a rank gives to MegaMoE.
#[derive(Clone, Copy)]
struct ExpertInputs {
    activations: Tensor,
    selected: [Tensor; 2],
}

struct LoopedProgram {
    embedding: Tensor,
    visits: Vec<LayerVisit>,
    layers: Vec<Layer>,
    gates: Vec<LoopGate>,
    score_bias: Tensor,
    final_norm: Tensor,
    lm_head: Tensor,
    hidden: Dim,
    window: Dim,
    rank_count: u32,
    draft: Option<Dflash2Draft>,
}

impl LoopedProgram {
    fn each_rank<Output>(&self, region: impl FnMut(u32) -> Output) -> Vec<Output> {
        dsl::per_rank_with_local_batch(self.rank_count, region)
    }

    /// Runs region on every rank, where the rank has rows.
    fn each_rank_with_rows<Output>(&self, mut region: impl FnMut(usize) -> Output) -> Vec<Output> {
        self.each_rank(|rank| dsl::when(&has_rows(GRAPH_ROWS), || region(rank as usize)))
    }

    #[program("forward")]
    fn forward(&self) {
        let mut inputs = self.each_rank_with_rows(|_| self.embed());
        // Positions of each row's last tokens; the later cycles attend to them in their own cache.
        let window_shape = || vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.window.clone())];
        let windows = self.each_rank(|_| dsl::on_batch(ATTENTION, || dsl::input_port("window_indices", window_shape(), DType::Fp32, false)));
        // By checkpoint layer: a later cycle reads what the same layer used in the first.
        let mut selections: Vec<Vec<Option<Selection>>> = vec![vec![None; self.layers.len()]; self.rank_count as usize];
        let mut entries: Vec<Option<CycleEntry>> = vec![None; self.rank_count as usize];
        let mut region = Region::Prelude;
        for (index, visit) in self.visits.iter().enumerate() {
            if visit.region != region {
                inputs = self.enter_region(visit.region, &inputs, &mut entries);
                region = visit.region;
            }
            self.tap_for_draft(index, &inputs);
            inputs = dsl::in_layer(index, || self.visit(visit, &inputs, &windows, &mut selections));
        }
        self.tap_for_draft(self.visits.len(), &inputs);
        let outputs = self.each_rank(|rank| {
            let normed = dsl::when(&has_rows(GRAPH_ROWS), || self.normalize("final_norm", inputs[rank as usize], self.final_norm).0);
            let sampled = dsl::view_with_rows(normed, LOGITS_ROWS, "sampled_rows");
            (normed, dsl::when(&has_rows(LOGITS_ROWS), || op::gemm("lm_head", sampled, self.lm_head.transposed(), GemmOutput::New)))
        });
        dsl::output_port("logits", outputs.iter().map(|&(_, logits)| logits).collect());
        if let Some(draft) = &self.draft {
            let scores = self.each_rank(|rank| draft.forward(dsl::view_with_rows(outputs[rank as usize].0, RowCountSource::Tokens, "draft_hidden")));
            dsl::output_port("draft_scores", scores);
        }
    }

    /// Copies the residual stream before visit `index` out for the draft, if it reads that one. Only the launch is recorded: the draft's
    /// graph does not read the copies, so their lifetime is not modeled.
    fn tap_for_draft(&self, index: usize, inputs: &[LayerInput]) {
        if self.draft.is_none() || !DRAFT_TAPS.contains(&index) {
            return;
        }
        self.each_rank_with_rows(|rank| match inputs[rank] {
            LayerInput::Open { sublayer_output, residual } => op::add("draft_tap.sum", sublayer_output, residual),
            LayerInput::Summed(stream) => op::elementwise("draft_tap.copy", &[stream], vec![self.hidden.clone()], DType::Bf16),
            LayerInput::Normed { .. } => panic!("the draft does not read the embedding"),
        });
    }

    /// Embedding and the first layer's input norm, one launch.
    fn embed(&self) -> LayerInput {
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(GRAPH_ROWS), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
        let row_bytes = self.hidden.clone() * DType::Bf16.size_bytes();
        let packed = op::elementwise_with_bytes("embedding", &[token_ids, self.embedding, self.layers[0].attention.input_norm], GRAPH_ROWS, row_bytes.clone() + 8, 2 * row_bytes,
            2 * self.hidden.clone(), DType::Bf16)
            .approximated(Approximation::PriceOnly("priced by the bytes it reads and writes per row; the launch looks up the embedding and normalizes it"));
        dsl::define_parts(packed, &[("stream", self.hidden.clone()), ("normed", self.hidden.clone())]);
        LayerInput::Normed { normed: dsl::part(packed, "normed"), residual: dsl::part(packed, "stream") }
    }

    /// Returns (normalized activation, residual stream).
    fn normalize(&self, name: &str, input: LayerInput, weight: Tensor) -> (Tensor, Tensor) {
        match input {
            LayerInput::Open { sublayer_output, residual } => (op::residual_rms_norm(name, sublayer_output, residual, weight), residual),
            LayerInput::Summed(stream) => (op::rms_norm(name, stream, weight, None), stream),
            LayerInput::Normed { normed, residual } => (normed, residual),
        }
    }

    /// Sums the residual stream; after a cycle keeps only the gate's share of what the cycle changed, and before one computes its gate.
    fn enter_region(&self, next: Region, inputs: &[LayerInput], entries: &mut [Option<CycleEntry>]) -> Vec<LayerInput> {
        self.each_rank_with_rows(|rank| {
            let LayerInput::Open { sublayer_output, residual } = inputs[rank] else { panic!("a region has at least one layer") };
            let mut stream = op::add("loop.residual_sum", sublayer_output, residual);
            if let Some(entry) = entries[rank].take() {
                stream = op::elementwise("loop.blend", &[entry.stream, stream, entry.gate], vec![self.hidden.clone()], DType::Bf16);
            }
            if let Region::Cycle(cycle) = next {
                let gate = &self.gates[cycle as usize];
                let normed = op::elementwise("loop.gate_norm", &[stream], vec![self.hidden.clone()], DType::Bf16);
                let score = op::gemm("loop.gate_proj", normed, gate.weight.transposed(), GemmOutput::New);
                let gate = op::elementwise_with_bytes("loop.gate_sigmoid", &[score, gate.bias], GRAPH_ROWS, Dim::lit(2), Dim::lit(2), Dim::lit(1), DType::Bf16);
                entries[rank] = Some(CycleEntry { stream, gate });
            }
            LayerInput::Summed(stream)
        })
    }

    fn visit(&self, visit: &LayerVisit, inputs: &[LayerInput], windows: &[Tensor], selections: &mut [Vec<Option<Selection>>]) -> Vec<LayerInput> {
        let index = visit.layer as usize;
        let layer = &self.layers[index];
        let attended = self.each_rank(|rank| {
            let rank = rank as usize;
            let norm_name = if matches!(inputs[rank], LayerInput::Open { .. }) { "attention.input_add_rms_norm" } else { "attention.input_norm" };
            let (normed, residual) = dsl::when(&has_rows(GRAPH_ROWS), || self.normalize(norm_name, inputs[rank], layer.attention.input_norm));
            let shared = if visit.repeats_layer() {
                selections[rank][index]
            } else if layer.attention.computes_index() {
                None
            } else {
                selections[rank][index - 1]
            };
            let banks = if visit.repeats_layer() { KeyBanks::SelectedAndWindow(windows[rank]) } else { KeyBanks::Selected };
            let (output, selection) = dsl::on_batch(ATTENTION, || layer.attention.forward(normed, shared, banks));
            selections[rank][index] = Some(selection);
            let output = dsl::view_with_rows(output, GRAPH_ROWS, "attention.sublayer_rows");
            (residual, dsl::when(&has_rows(GRAPH_ROWS), || op::residual_rms_norm("post_attention_norm", output, residual, layer.post_attention_norm)))
        });
        let outputs = match &layer.feed_forward {
            FeedForward::Dense(mlp) => self.each_rank_with_rows(|rank| mlp.forward(attended[rank].1)),
            FeedForward::Moe(moe) => {
                let inputs = self.each_rank_with_rows(|rank| self.stage_experts(moe, attended[rank].1));
                self.mega_moe(moe, &inputs)
            }
        };
        self.each_rank(|rank| LayerInput::Open {
            sublayer_output: dsl::view_with_rows(outputs[rank as usize], GRAPH_ROWS, "ffn.output_rows"),
            residual: attended[rank as usize].0,
        })
    }

    fn stage_experts(&self, moe: &MoeWeights, normed: Tensor) -> ExpertInputs {
        let logits = op::router_gate("moe.router", normed, moe.router);
        let (weights, ids) = op::sigmoid_topk_select("moe.router_select", logits, self.score_bias, &moe.routing);
        let local_experts = moe.routing.num_experts.get() / self.rank_count;
        let activations = op::moe_nvfp4_input_staging("moe.input_staging", normed, &[weights, ids], moe.routing.top_k, local_experts, Some(SHARED_EXPERT_DTYPE));
        ExpertInputs { activations, selected: [weights, ids] }
    }

    fn mega_moe(&self, moe: &MoeWeights, inputs: &[ExpertInputs]) -> Vec<Tensor> {
        let weights: Vec<[Tensor; 2]> = moe.experts.iter().map(|experts| [experts.gate_up, experts.down]).collect();
        let entered = self.each_rank(|rank| dsl::view_with_rows(inputs[rank as usize].activations, RowCountSource::PaddedTokens, "moe.entered_activations"));
        let ranks: Vec<MegaMoeRankInputs> = entered.into_iter().zip(inputs).zip(&weights)
            .map(|((activations, inputs), experts)| MegaMoeRankInputs { activations, selected: &inputs.selected, experts }).collect();
        let experts = ExpertGroup {
            swiglu_limit: None,
            rank_count: self.rank_count,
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
        op::mega_moe("moe.mega_moe", &ranks, SCHEDULED_ROWS, Some(shared), SHARED_EXPERT_DTYPE, &experts, false)
    }
}

/// The kernels of vLLM's nightly for this model; the attention calls are in [`crate::layers::looped_attention`].
fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new()
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<ResidualRmsNormSpec>(&["vllm_cuda"])
        .kind::<RmsNormSpec>(&["vllm_cuda"])
        .kind::<SiluAndMulSpec>(&["vllm_cuda"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
        .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"])
        // MLA.
        .kind::<MlaNormRopeCacheWriteSpec>(&["vllm_triton"])
        .kind::<MlaQueryRopeFp8QuantSpec>(&["vllm_cutedsl"])
        .call("attention.q_absorb", &["torch_mla_q_absorb"])
        .call("attention.v_up", &["torch_bmm_head_weights", "vllm_cutedsl_head_gemv"])
        .kind::<BatchedGemmGroupFp8QuantSpec>(&["vllm_cutedsl"])
        .kind::<DsaSparseMlaPrefillSpec>(&["vllm_nvfp4_gather_flash_attention"])
        .kind::<DsaSparseMlaAttentionSpec>(&["flashinfer_prims_ts_nvfp4"])
        .call("attention.sparse_decode_two_banks", &["vllm_sparse_decode_nvfp4"])
        .kind::<AttentionStateMergeSpec>(&["vllm_triton"])
        // Indexer.
        .call("indexer.head_weights", &["deepgemm_cublaslt"])
        .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
        .kind::<DsaTopkPrefillSpec>(&["flashinfer_gvr2"])
        .kind::<DsaMqaTopkPrefillSpec>(&["vllm_cuda"])
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
        .kind::<DsaPersistentTopkDecodeSpec>(&["flashinfer_gvr2"])
        .kind::<DsaSparseIndexRemapSpec>(&["vllm_triton"])
        // MoE.
        .call("moe.router", &["vllm_gate_linear"])
        .kind::<MoeGroupedTopkSpec>(&["vllm_cuda"])
        .kind::<MoeNvfp4InputStagingSpec>(&["vllm_triton"])
        .kind::<MegaMoeSpec>(&["deepgemm_nvfp4_mxfp8_shared_sm100"])
}

/// demand is that of the MoE visits, in order: with a draft, of draft_tokens + 1 consecutive rows per request, otherwise of one.
pub fn build(name: String, looped: &LoopedModelCfg, parallel: &LoopedDataParallel, demand: &ExpertDemand, dflash2: Option<&Dflash2Deployment>, bridge: &PerfApiBridge)
    -> Result<UnisonLoopedDpModel, BuildError> {
    let invalid = |reason: String| BuildError::InvalidProgram { program: name.clone(), reason };
    let model = &looped.layers;
    if demand.num_experts() != model.num_experts.get() as usize {
        return Err(invalid(format!("the expert demand covers {} experts, but the model has {}", demand.num_experts(), model.num_experts.get())));
    }
    check_deployment(model, parallel.ep_size, parallel.max_model_len, &parallel.cudagraph_capture_sizes).map_err(invalid)?;
    if let Some(dflash2) = dflash2 {
        check_dflash2(&name, dflash2)?;
    }
    let draft_tokens = dflash2.map_or(0, |dflash2| dflash2.draft_tokens);
    // A verify step replays the next graph that holds it, and the program fills that graph with whole requests.
    let (mut smaller, verify_width) = (0, draft_tokens + 1);
    for &size in &parallel.cudagraph_capture_sizes {
        if size % verify_width != 0 && size / verify_width > smaller / verify_width {
            return Err(invalid(format!("a verify step replays CUDA graph size {size}, which does not hold whole requests of {verify_width} rows")));
        }
        smaller = size;
    }
    let mut layout = kv_cache_layout(looped);
    let sm_count = common::gpu::sm_count(&parallel.gpu_name).ok_or_else(|| invalid(format!("gpu/spec.json records no sm_count for {}", parallel.gpu_name)))?;
    let rank_count = u32::from(parallel.ep_size);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(crate::batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(&[GRAPH_ROWS, SCHEDULED_ROWS]);
        let hidden = model.hidden_dim.clone();
        let layer = |index: usize| Layer {
            attention: NvfpCacheMlaBlock::new(index, looped, parallel.max_model_len, sm_count, draft_tokens + 1),
            post_attention_norm: DecoderLayer::norm_weight(index, model),
            feed_forward: if model.mlp_layer_types[index] == "dense" {
                let intermediate = model.dense_intermediate_dim.clone();
                FeedForward::Dense(DenseMlp { weights: SwigluMlp::new(index, "dense_ffn", &hidden, intermediate.clone(), DType::Fp8E4m3), intermediate })
            } else {
                FeedForward::Moe(MoeWeights::new(index, model, routing(model, demand), ExpertSplit::ByExpert { rank_count }, 1, DType::Nvfp4E2m1, DType::Fp8E4m3))
            },
        };
        let draft = dflash2.map(|dflash2| {
            let single = CommunicationGroup { rank_count: 1, fabric: Fabric::Nvlink };
            let draft = Dflash2Draft::new(&GLM54_DFLASH2, single, dflash2.draft_tokens, dflash2.sliding_window, DRAFT_CACHE_DTYPE, &dflash2.chain);
            layout = layout.clone().with_part(
                KvCachePart::sliding_window("dflash2_draft", dflash2.sliding_window, draft.kv_bytes_per_token(), KvPrecision::of(draft.kv_dtype()))
                    .padded_to(unwindowed_token_bytes(looped))
                    .held_by(ModelRole::Draft),
            );
            draft
        });
        LoopedProgram {
            embedding: dsl::parameter("embedding.weight", vec![model.vocab_size.clone(), hidden.clone()], DType::Bf16),
            visits: looped.schedule.visits(),
            layers: (0..model.num_layers as usize).map(layer).collect(),
            gates: (0..looped.schedule.cycles).map(|cycle| LoopGate {
                weight: dsl::parameter(&format!("loop_gate.{cycle}.weight"), vec![Dim::lit(1), hidden.clone()], DType::Bf16),
                bias: dsl::parameter(&format!("loop_gate.{cycle}.bias"), vec![Dim::lit(1)], DType::Bf16),
            }).collect(),
            score_bias: dsl::parameter("moe.router.score_bias", vec![model.num_experts.clone()], DType::Fp32),
            final_norm: dsl::parameter("final_norm.weight", vec![hidden.clone()], DType::Bf16),
            lm_head: dsl::parameter("lm_head.weight", vec![model.vocab_size.clone(), hidden.clone()], DType::Bf16),
            hidden,
            window: Dim::param("loop_swa_window", looped.schedule.window),
            rank_count,
            draft,
        }.forward();
    });
    let backends = match dflash2 {
        Some(dflash2) => Dflash2Draft::add_backends(&dflash2.chain, backend_defaults()),
        None => backend_defaults(),
    };
    let forward = CompiledProgram::build(&recording, "forward", &name, LayerFolding::AllIdentical, &backends, bridge)?;
    Ok(UnisonLoopedDpModel { name, forward, parallel: parallel.clone(), draft_tokens, kv_cache_layout: layout })
}

/// One MLA layer's NVFP4 latent and FP8 rope key.
const LATENT_BYTES: u64 = (KV_LORA_RANK / 2 + KV_LORA_RANK / 16 + ROPE_DIM) as u64;

/// What the parts that keep every token store of each.
fn unwindowed_token_bytes(looped: &LoopedModelCfg) -> u64 {
    u64::from(looped.layers.num_layers) * LATENT_BYTES + looped.layers.full_index_layers.len() as u64 * indexer_bytes_per_layer_token()
}

/// One rank's KV. A layer that a later cycle runs again keeps a second, windowed latent; that visit has no index keys.
/// vLLM gives each window its own blocks out of the one pool, and a block has the size the unwindowed parts need, so a
/// window pads to it (`kv_cache_planning.py`, `_get_packed_kv_cache_groups`).
fn kv_cache_layout(looped: &LoopedModelCfg) -> KvCacheLayout {
    let precision = || KvPrecision::mixed(&[
        ("latent", KvElements::block_scaled(ElementType::Fp4E2m1, ElementType::Fp8E4m3, 16)),
        ("rope key", KvElements::plain(ElementType::Fp8E4m3)),
    ]);
    KvCacheLayout::new()
        .with_part(KvCachePart::per_token(MLA_LATENT_PART, u64::from(looped.layers.num_layers) * LATENT_BYTES, precision()))
        .with_part(
            KvCachePart::sliding_window("mla_later_cycle", looped.schedule.window, u64::from(looped.schedule.windowed_visits()) * LATENT_BYTES, precision())
                .padded_to(unwindowed_token_bytes(looped)),
        )
        .with_part(KvCachePart::per_token("indexer", looped.layers.full_index_layers.len() as u64 * indexer_bytes_per_layer_token(), DSA_INDEX_KEY_PRECISION))
}

// ───────────────────────── Sim interface ─────────────────────────

/// Runs as [`IterwiseUnifiedModel`] when draft_tokens is 0, otherwise as [`SpeculativeUnifiedModel`].
pub struct UnisonLoopedDpModel {
    pub name: String,
    pub forward: CompiledProgram,
    parallel: LoopedDataParallel,
    draft_tokens: u32,
    kv_cache_layout: KvCacheLayout,
}

impl UnisonLoopedDpModel {
    fn iteration_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        if input.draft_tokens != self.draft_tokens {
            return Err(format!("draft_tokens {} differs from the deployment's {}", input.draft_tokens, self.draft_tokens));
        }
        let verify_width = self.draft_tokens + 1;
        let batch = normalize_input(input, self.parallel.ep_size, self.parallel.max_model_len, &self.parallel.cudagraph_capture_sizes)?;
        if batch.gathered_tokens == 0 {
            return Err("an iteration needs at least one token".to_string());
        }
        let ranks: Vec<IterationBatch> = batch.groups.iter().enumerate().map(|(rank, group)| {
            let mut rank_batch = group_batch(group, verify_width)
                .with_row_count("graph_rows", batch.rows[rank])
                .with_row_count("scheduled_rows", input.groups[rank].batch_tokens);
            rank_batch.padded_token_count = batch.rows[rank];
            rank_batch.decode_requests = input.groups[rank].decode_requests.iter().map(|request| DecodeRequest::single(request.kv_len)).collect();
            rank_batch
        }).collect();
        // The ranks agree on the lowest mode: one prefilling rank breaks every rank's graph at attention.
        let replay = if batch.replays_graph && ranks.iter().all(is_uniform_decode) { GraphReplay::WholeStep } else { GraphReplay::BrokenAtAttention };
        let ranks = ranks.into_iter().zip(&batch.rows).zip(&input.groups).map(|((rank_batch, &graph_rows), group)| {
            let rank_batch = with_attention_details(with_graph_rows(rank_batch, graph_rows, replay, verify_width), replay);
            if self.draft_tokens == 0 { rank_batch } else { draft_batches(rank_batch, group, self.draft_tokens) }
        }).collect();
        let scheduled = input.groups.iter().map(|group| group.batch_tokens).sum();
        Ok(IterationBatch::from_rank_batches(ranks).with_row_count("scheduled_rows", scheduled))
    }

    fn checked_batch(&self, input: &SpeculativeArchInput) -> IterationBatch {
        self.iteration_batch(input).unwrap_or_else(|reason| panic!("{}: {reason}", self.name))
    }
}

/// Adds to the [`ATTENTION`] batch what this engine's attention also depends on.
fn with_attention_details(mut batch: IterationBatch, replay: GraphReplay) -> IterationBatch {
    let attention = batch.step(BatchStep::Named(ATTENTION)).clone();
    let decode_rows = attention.decode_row_count();
    let decode = IterationBatch { token_count: decode_rows, padded_token_count: decode_rows, request_count: attention.decode_requests.len() as u32, decode_requests: attention.decode_requests.clone(), ..Default::default() };
    let quantizes = replay == GraphReplay::WholeStep && attention.token_count > HEAD_GEMV_MAX_ROWS;
    let detailed = attention.with_named_batch(DECODE_REQUESTS, decode).with_flag(VALUE_QUANTIZED_WITH_UP, quantizes);
    let (_, slot) = batch.named_batches.iter_mut().find(|(name, _)| *name == ATTENTION).expect("found above");
    *slot = detailed;
    batch
}

impl IterwiseUnifiedModel for UnisonLoopedDpModel {
    fn check_input(&self, input: &UnifiedArchInput) -> Result<(), String> {
        self.iteration_batch(&input.without_drafts()).map(drop)
    }
    fn eval_iter(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.checked_batch(&input.without_drafts()), slots, scratch)
    }
    fn eval_iter_with_inputs(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&self.checked_batch(&input.without_drafts()), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    /// The top-k cap and the later cycles' window make the necessary work vary with each request's context.
    fn logs_decode_kv_lens(&self) -> bool {
        true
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

impl SpeculativeUnifiedModel for UnisonLoopedDpModel {
    fn check_input(&self, input: &SpeculativeArchInput) -> Result<(), String> {
        self.iteration_batch(input).map(drop)
    }
    fn eval_speculative_iter(&self, input: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.checked_batch(input), slots, scratch)
    }
    fn eval_speculative_iter_with_inputs(&self, input: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&self.checked_batch(input), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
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
