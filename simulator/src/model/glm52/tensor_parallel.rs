//! GLM-5.2 NVFP4 with TP = EP. Every GPU has all the rows and a share of the heads and experts; each sublayer ends in an all-reduce.
//!
//! ```text
//! embedding → all-reduce
//! 78 layers: attention → all-reduce+norm → dense FFN, or router, shared ∥ routed experts → all-reduce
//! → final norm → lm_head
//! Speculation adds one proposer:
//!   MTP layer: one pass over all rows (fills its own KV), then draft_tokens − 1 recurrent passes with one row per request
//!   DFlash2: a separate draft checkpoint on the target's TP group that computes the whole block at once (GLM-5.3)
//! ```
//! All ranks do the same work, except the routed experts, which are ordered by load. Wall time is the slowest rank's, so each part is a
//! `dsl::per_rank` region.

use std::ops::Range;

use crate::contract::{IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::model::glm52::vllm_rules::{
    Glm52VllmNvfp4DsaMoeParallel, NormalizedBatch, VerifyDecodeSplit, kv_cache_layout, normalize_input, normalize_speculative_input,
};
use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::all_reduce_fusion::fused_all_reduce_refusal;
use crate::timing::kernels::{
    AllReduceFusionSpec, AllReduceResidualRmsNormSpec, AllReduceSpec, Bf16FusedMoeSpec, DsaIndexCacheAppendSpec, DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec,
    DsaPersistentTopkDecodeSpec, DsaSparseIndexRemapSpec, DsaSparseMlaAttentionSpec, DsaSparseMlaPrefillSpec, DsaTopkPrefillSpec, ElementwiseSpec, MlaCacheAppendSpec,
    Nvfp4FusedMoeSpec, Nvfp4QuantSpec, ResidualRmsNormSpec, RmsNormSpec, SingleGemmSpec, VllmMlaRopeSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::model::dflash2_draft::{draft_batches, Dflash2Draft, Dflash2DraftChain};
use crate::op::{self, AllReduceNormNames, CommunicationGroup, GemmOutput};
use crate::model::dflash2_draft::checkpoint::GLM53_DFLASH2;

use super::attention::{AttentionKernels, AttentionPath, SelectedTokens, SparseMlaBlock};
use super::batch::{group_batch, request_endpoint_batch, ATTENTION, LOGITS_ROWS};
use super::ffn::{routing, ExpertSplit, MoeWeights, SwigluMlp};
use super::mtp::MtpEnds;

/// The recurrent MTP passes: one row per request.
const RECURRENT_DRAFT: &str = "recurrent_draft";

const FUSED_ALL_REDUCE_BACKENDS: &[&str] = &["flashinfer_trtllm"];

fn backend_defaults() -> BackendDefaults {
    with_torch_linear(rank_local_backends(), &MOE_LINEAR_CALLS)
}

fn rank_local_backends() -> BackendDefaults {
    common_backends_by_kind(&["flashinfer_trtllm_fp8"])
        .kind::<DsaPersistentTopkDecodeSpec>(&["vllm_cuda"])
        .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_sm100"])
        .kind::<Bf16FusedMoeSpec>(&["flashinfer_trtllm_sm100"])
        .kind::<AllReduceSpec>(&["nccl", "nvshmem"])
        .kind::<AllReduceFusionSpec>(FUSED_ALL_REDUCE_BACKENDS)
        .kind::<AllReduceResidualRmsNormSpec>(FUSED_ALL_REDUCE_BACKENDS)
}

/// Backends of vLLM's GLM-5.2 NVFP4 graph that do not depend on the sharding. separate_shared_experts: false when MegaMoE fuses them.
pub fn common_backends(separate_shared_experts: bool) -> BackendDefaults {
    with_torch_linear(common_backends_by_kind(&["flashinfer_trtllm_fp8"]), if separate_shared_experts { &MOE_LINEAR_CALLS } else { &MOE_LINEAR_CALLS[..1] })
}

const MOE_LINEAR_CALLS: [&str; 3] = ["moe.router", "moe.shared_experts.gate_up", "moe.shared_experts.down"];

/// Only the entries given by kernel kind. sparse_attention is the sparse attention kernel for decode.
pub fn common_backends_by_kind(sparse_attention: &[&'static str]) -> BackendDefaults {
    BackendDefaults::new()
        .kind::<ResidualRmsNormSpec>(&["vllm_cuda"])
        .kind::<RmsNormSpec>(&["flashinfer"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<VllmMlaRopeSpec>(&["vllm_inductor"])
        .call("attention.q_absorb", &["torch_mla_q_absorb"])
        .call("attention.v_up", &["torch_mla_v_up"])
        .kind::<DsaIndexCacheAppendSpec>(&["vllm_cuda"])
        .kind::<DsaTopkPrefillSpec>(&["vllm_cuda"])
        .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
        .kind::<DsaSparseMlaPrefillSpec>(&["flashinfer_trtllm_fp8"])
        .kind::<DsaSparseMlaAttentionSpec>(sparse_attention)
        .kind::<MlaCacheAppendSpec>(&["vllm_cuda"])
        .kind::<DsaSparseIndexRemapSpec>(&["vllm_triton"])
        .kind::<Nvfp4QuantSpec>(&["vllm_cuda"])
}

/// The unquantized router and shared experts run F.linear in the Torch / CUDA environment vLLM ships with.
fn with_torch_linear(backends: BackendDefaults, calls: &[&str]) -> BackendDefaults {
    calls.iter().fold(backends, |backends, name| backends.call(name, &["torch_linear_vllm"]))
}

/// The table for one pipeline stage: no collectives.
pub fn single_gpu_backends(has_moe: bool) -> BackendDefaults {
    if has_moe { backend_defaults() } else { rank_local_backends() }
}

pub enum FeedForward {
    Dense(SwigluMlp),
    Moe(MoeWeights),
}

/// One decoder layer: the weights of its two sublayers. Attention's input norm is in the attention block.
pub struct DecoderLayer {
    pub attention: SparseMlaBlock,
    pub post_attention_norm: Tensor,
    pub feed_forward: FeedForward,
}

impl DecoderLayer {
    pub fn norm_weight(layer: usize, model: &Glm52ModelCfg) -> Tensor {
        dsl::parameter(&format!("layers.{layer}.post_attention_norm.weight"), vec![model.hidden_dim.clone()], DType::Bf16)
    }

    /// A body layer: the checkpoint's layer tables decide dense or sparse, and whether it computes top-k or shares an earlier layer's.
    /// Heads and the dense and shared-expert widths are split by path.tensor_parallel_size, the experts over expert_rank_count ranks.
    pub fn body(layer: usize, model: &Glm52ModelCfg, expert_rank_count: u32, demand: &ExpertDemand, path: &AttentionPath) -> Self {
        let dense = model.mlp_layer_types[layer] == "dense";
        DecoderLayer {
            attention: SparseMlaBlock::new(layer, model, model.full_index_layers.contains(&(layer as u32)), path),
            post_attention_norm: Self::norm_weight(layer, model),
            feed_forward: if dense {
                FeedForward::Dense(SwigluMlp::new(layer, "dense_ffn", &model.hidden_dim, model.dense_intermediate_dim.clone() / Dim::param("tp", path.tensor_parallel_size), DType::Bf16))
            } else {
                FeedForward::Moe(MoeWeights::new(layer, model, routing(model, demand), ExpertSplit::ByExpert { rank_count: expert_rank_count }, path.tensor_parallel_size, DType::Nvfp4E2m1, DType::Bf16))
            },
        }
    }
}

/// The residual stream and the latest sublayer output (the next norm's launch adds it to the residual stream).
#[derive(Clone, Copy)]
pub struct Hidden {
    pub sublayer_output: Tensor,
    pub residual: Tensor,
}

/// The TP group: every GPU has all the rows.
#[derive(Clone, Copy)]
struct TensorParallel {
    group: CommunicationGroup,
}

impl TensorParallel {
    fn rank_count(&self) -> u32 {
        self.group.rank_count
    }

    /// Every rank does the same work; returns one rank's output.
    fn each_rank<Output: dsl::Stash>(&self, region: impl FnMut(u32) -> Output) -> Output {
        dsl::own_rank("tensor_parallel_ranks", dsl::per_rank(self.rank_count(), region))
    }

    /// No collective with a single rank.
    fn all_reduce(&self, name: &str, partial: Tensor) -> Tensor {
        if self.rank_count() == 1 { partial } else { op::fusion_or_nccl_all_reduce(name, partial, self.group) }
    }

    fn layer(&self, layer: &DecoderLayer, hidden: Hidden, selected: &mut Option<SelectedTokens>) -> Hidden {
        let shared_index = *selected;
        let (partial, layer_index) = dsl::on_batch(ATTENTION, || self.each_rank(|_| {
            let mut rank_selected = shared_index;
            (layer.attention.forward(hidden.sublayer_output, hidden.residual, &mut rank_selected), rank_selected)
        }));
        *selected = layer_index;
        // Attention launches at the full verify width; from here on only the real rows.
        let partial = dsl::view_with_rows(partial, RowCountSource::Tokens, "attention.output_rows");
        let names = AllReduceNormNames { all_reduce: "attention.all_reduce", fused: Some("attention.all_reduce_residual_norm") };
        let (residual, normed) = op::all_reduce_then_norm(&names, partial, hidden.residual, layer.post_attention_norm, self.group, None,
            |summed| self.each_rank(|_| op::residual_rms_norm("post_attention_norm", summed, hidden.residual, layer.post_attention_norm)));
        let partial = match &layer.feed_forward {
            FeedForward::Dense(mlp) => self.each_rank(|_| mlp.forward(normed)),
            FeedForward::Moe(moe) => {
                let router_logits = self.each_rank(|_| moe.router_logits(normed));
                self.each_rank(|rank| moe.shared_and_routed(normed, router_logits, rank))
            }
        };
        Hidden { sublayer_output: self.all_reduce("ffn.all_reduce", partial), residual }
    }
}

/// One MTP pass: combine inputs → bf16 sparse layer → sampling head.
struct MtpPass {
    ends: MtpEnds,
    layer: DecoderLayer,
}

impl MtpPass {
    /// The first pass, with the MTP layer's weights.
    fn new(layer: usize, model: &Glm52ModelCfg, rank_count: u32, demand: &ExpertDemand, path: &AttentionPath, target: &Target) -> Self {
        MtpPass {
            ends: MtpEnds::new(layer, model, target.embedding, target.lm_head),
            layer: DecoderLayer {
                attention: SparseMlaBlock::new(layer, model, true, path),
                post_attention_norm: DecoderLayer::norm_weight(layer, model),
                feed_forward: FeedForward::Moe(MoeWeights::new(layer, model, routing(model, demand), ExpertSplit::ByExpert { rank_count }, rank_count, DType::Bf16, DType::Bf16)),
            },
        }
    }

    /// A recurrent pass of the same layer: the checkpoint has one MTP layer, and the engine runs it for every draft token.
    fn recurrent(&self, model: &Glm52ModelCfg, demand: &ExpertDemand, computes_index: bool) -> Self {
        let FeedForward::Moe(moe) = &self.layer.feed_forward else { unreachable!("the MTP layer is sparse") };
        MtpPass {
            ends: self.ends.clone(),
            layer: DecoderLayer {
                attention: self.layer.attention.one_row_pass(computes_index),
                post_attention_norm: self.layer.post_attention_norm,
                feed_forward: FeedForward::Moe(MoeWeights { routing: routing(model, demand), ..moe.clone() }),
            },
        }
    }

    /// Takes the previous pass's hidden, returns this pass's, not normalized. Only each request's last row enters the sampling head.
    fn forward(&self, tensor_parallel: &TensorParallel, previous_hidden: Tensor, selected: &mut Option<SelectedTokens>) -> Tensor {
        let combined = tensor_parallel.each_rank(|_| self.ends.combine_inputs(previous_hidden));
        let hidden = dsl::call_prefix("mtp", || tensor_parallel.layer(&self.layer, Hidden { sublayer_output: combined, residual: combined }, selected));
        tensor_parallel.each_rank(|_| self.ends.logits(hidden));
        hidden.sublayer_output
    }
}

struct MtpDraft {
    /// Runs first, on all rows of the iteration.
    first: MtpPass,
    /// Then one row per request, for each further draft token. They differ only by a few tokens of context, so all are priced at the mean
    /// and compile into one fold.
    recurrent: MtpPass,
    draft_tokens: u32,
}

/// The target model: 78 layers and the output head.
pub struct Target {
    embedding: Tensor,
    layers: Vec<DecoderLayer>,
    final_norm: Tensor,
    lm_head: Tensor,
    index_top_k: u32,
    tensor_parallel: TensorParallel,
}

impl Target {
    pub fn new(model: &Glm52ModelCfg, rank_count: u32, demand: &ExpertDemand, path: &AttentionPath) -> Self {
        let hidden = model.hidden_dim.clone();
        Target {
            embedding: dsl::parameter("embedding.weight", vec![model.vocab_size.clone(), hidden.clone()], DType::Bf16),
            layers: (0..model.num_layers as usize).map(|layer| DecoderLayer::body(layer, model, rank_count, demand, path)).collect(),
            final_norm: dsl::parameter("final_norm.weight", vec![hidden.clone()], DType::Bf16),
            lm_head: dsl::parameter("lm_head.weight", vec![model.vocab_size.clone() / Dim::param("tp", rank_count), hidden], DType::Bf16),
            index_top_k: model.index_top_k,
            tensor_parallel: TensorParallel { group: CommunicationGroup { rank_count, fabric: Fabric::Nvlink } },
        }
    }

    /// Returns the hidden after the final norm [Tokens, hidden] and the logits.
    pub fn forward(&self) -> (Tensor, Tensor) {
        let hidden = self.forward_layers(0..self.layers.len(), self.embed(), &mut None);
        self.output_head(hidden)
    }

    /// One pipeline stage. A later stage receives the residual stream and the sublayer output not yet added to it, plus the selected
    /// indices if its first layer shares top-k.
    #[program("stage")]
    pub fn stage(&self, layers: Range<usize>) {
        let row = |width: Dim| vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)];
        let hidden_width = self.final_norm.last_dim();
        let hidden = if layers.start == 0 { self.embed() } else {
            Hidden {
                sublayer_output: dsl::input_port("sublayer_output", row(hidden_width.clone()), DType::Bf16, false),
                residual: dsl::input_port("residual", row(hidden_width), DType::Bf16, false),
            }
        };
        let mut selected = (!self.layers[layers.start].attention.computes_index()).then(|| SelectedTokens {
            indices: dsl::input_port("selected_tokens", row(Dim::param("index_topk", self.index_top_k)), DType::Fp32, false),
            indexer_query: None,
        });
        let last = layers.end == self.layers.len();
        let hidden = self.forward_layers(layers, hidden, &mut selected);
        if last {
            dsl::output_port("logits", vec![self.output_head(hidden).1]);
        } else {
            dsl::output_port("hidden", vec![hidden.sublayer_output, hidden.residual]);
        }
    }

    fn embed(&self) -> Hidden {
        let tensor_parallel = self.tensor_parallel;
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
        let embedded = tensor_parallel.each_rank(|_| op::embedding_with_token_ids("embedding", token_ids, self.embedding));
        let embedded = tensor_parallel.all_reduce("embedding_all_reduce", embedded);
        Hidden { sublayer_output: embedded, residual: embedded }
    }

    fn forward_layers(&self, layers: Range<usize>, hidden: Hidden, selected: &mut Option<SelectedTokens>) -> Hidden {
        layers.fold(hidden, |hidden, index| dsl::in_layer(index, || self.tensor_parallel.layer(&self.layers[index], hidden, selected)))
    }

    fn output_head(&self, hidden: Hidden) -> (Tensor, Tensor) {
        let tensor_parallel = self.tensor_parallel;
        let normed = tensor_parallel.each_rank(|_| op::residual_rms_norm("final_norm", hidden.sublayer_output, hidden.residual, self.final_norm));
        let sampled = dsl::view_with_rows(normed, LOGITS_ROWS, "sampled_rows");
        let logits = tensor_parallel.each_rank(|_| op::gemm("lm_head", sampled, self.lm_head.transposed(), GemmOutput::New));
        (normed, logits)
    }
}

enum Draft {
    None,
    Mtp(MtpDraft),
    Dflash2(Box<Dflash2Draft>),
}

struct Glm52 {
    target: Target,
    draft: Draft,
}

impl Glm52 {
    #[program("forward")]
    fn forward(&self) {
        let (hidden, logits) = self.target.forward();
        dsl::output_port("logits", vec![logits]);
        let draft = match &self.draft {
            Draft::None => return,
            Draft::Mtp(draft) => draft,
            Draft::Dflash2(draft) => return dsl::output_port("draft_scores", vec![draft.forward(hidden)]),
        };
        let (tensor_parallel, first_layer) = (self.target.tensor_parallel, self.target.layers.len());
        let mut selected = None;
        let hidden = dsl::in_layer(first_layer, || draft.first.forward(&tensor_parallel, hidden, &mut selected));
        dsl::on_batch(RECURRENT_DRAFT, || {
            // Only each request's last row goes on; the shared indices are taken at that row too.
            let last_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::Tokens, name);
            let hidden = last_rows(hidden, "mtp.last_hidden");
            let first = selected.expect("the first MTP pass computes its own top-k");
            let mut selected = Some(SelectedTokens { indices: dsl::on_batch(ATTENTION, || last_rows(first.indices, "mtp.last_selected_tokens")), ..first });
            (1..draft.draft_tokens as usize).fold(hidden, |hidden, step| {
                dsl::in_layer(first_layer + step, || draft.recurrent.forward(&tensor_parallel, hidden, &mut selected))
            })
        });
    }
}

/// MTP speculation: tokens drafted per round, and the expert demand of the passes.
#[derive(Clone)]
pub struct MtpDeployment {
    pub draft_tokens: u32,
    /// The first pass always computes top-k; with IndexShare the recurrent passes share it.
    pub mode: Glm52MtpMode,
    /// First pass: draft_tokens + 1 consecutive rows per request.
    pub first_demand: ExpertDemand,
    /// Recurrent passes: one row per request.
    pub recurrent_demand: ExpertDemand,
}

/// DFlash2 speculation (the GLM-5.3 draft checkpoint).
#[derive(Clone)]
pub struct Dflash2Deployment {
    pub draft_tokens: u32,
    /// Longest context each draft layer reads.
    pub sliding_window: u32,
    pub chain: Dflash2DraftChain,
}

#[derive(Clone, Copy)]
enum Proposer<'a> {
    None,
    Mtp(&'a MtpDeployment),
    Dflash2(&'a Dflash2Deployment),
}

impl Proposer<'_> {
    fn draft_tokens(&self) -> u32 {
        match self {
            Proposer::None => 0,
            Proposer::Mtp(mtp) => mtp.draft_tokens,
            Proposer::Dflash2(dflash2) => dflash2.draft_tokens,
        }
    }
}

pub fn attention_path(parallel: &Glm52VllmNvfp4DsaMoeParallel, verify_width: u32) -> AttentionPath {
    AttentionPath {
        tensor_parallel_size: u32::from(parallel.ep_size),
        max_model_len: parallel.max_model_len,
        verify_width,
        linear_dtype: DType::Bf16,
        decode_topk_measured: false,
        kernels: AttentionKernels::TrtllmFp8,
        scoring_heads: None,
        prefill_rows_follow_decode: true,
    }
}

fn check_partition(name: &str, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, proposer: Proposer) -> Result<(), BuildError> {
    let rank_count = u32::from(parallel.ep_size);
    let gpus_per_node = u32::from(parallel.nvl_num_gpu);
    let mtp_demands = if let Proposer::Mtp(mtp) = proposer { vec![&mtp.first_demand, &mtp.recurrent_demand] } else { Vec::new() };
    let demanded_experts = std::iter::once(demand).chain(mtp_demands).map(ExpertDemand::num_experts).find(|&experts| experts != model.num_experts.get() as usize);
    let divisions = [("experts", model.num_experts.get()), ("attention heads", model.num_attention_heads.get()), ("vocab", model.vocab_size.get()),
        ("dense width", model.dense_intermediate_dim.get()), ("shared expert width", model.moe_intermediate_dim.get() * model.num_shared_experts)];
    let reason = match divisions.iter().find(|(_, value)| rank_count < 2 || value % rank_count != 0) {
        Some((what, value)) => format!("{what} {value} cannot be split over ep_size {rank_count} (at least 2)"),
        None if parallel.max_model_len == 0 || parallel.max_model_len > model.max_context.get() => format!("max_model_len {} is outside the checkpoint's range", parallel.max_model_len),
        None if gpus_per_node == 0 || rank_count % gpus_per_node != 0 => format!("nvl_num_gpu {gpus_per_node} must be a positive divisor of ep_size {rank_count}"),
        None if demanded_experts.is_some() => format!("the expert demand covers {} experts, but the model has {}", demanded_experts.unwrap_or_default(), model.num_experts.get()),
        // The fused all-reduce has been measured at a few TP sizes only; the others have no row in profile.db.
        None => match fused_all_reduce_refusal(FUSED_ALL_REDUCE_BACKENDS, &parallel.gpu_name, rank_count) {
            Some(reason) => reason,
            None => return Ok(()),
        },
    };
    Err(BuildError::InvalidProgram { program: name.to_string(), reason })
}

/// Deployment without speculation: one row per decode request.
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<UnisonGlm52TpModel, BuildError> {
    build_program(name, model, parallel, demand, Proposer::None, folding, bridge)
}

/// Deployment with MTP speculation. demand is that of the 75 sparse body layers, draft_tokens + 1 consecutive rows per request.
pub fn build_speculative(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, mtp: &MtpDeployment, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm52TpModel, BuildError> {
    if mtp.draft_tokens == 0 || mtp.mode == Glm52MtpMode::Off {
        return Err(BuildError::InvalidProgram { program: name, reason: "MTP speculation needs draft_tokens > 0 and the MTP layer enabled".to_string() });
    }
    build_program(name, model, parallel, demand, Proposer::Mtp(mtp), folding, bridge)
}

/// Deployment with DFlash2 speculation. demand is as in [`build_speculative`].
pub fn build_dflash2(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, dflash2: &Dflash2Deployment, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm52TpModel, BuildError> {
    check_dflash2(&name, dflash2)?;
    build_program(name, model, parallel, demand, Proposer::Dflash2(dflash2), folding, bridge)
}

/// draft_tokens may exceed the checkpoint's block length.
pub fn check_dflash2(name: &str, dflash2: &Dflash2Deployment) -> Result<(), BuildError> {
    let reason = if dflash2.draft_tokens == 0 || dflash2.sliding_window == 0 {
        "DFlash2 needs draft_tokens and sliding_window above 0".to_string()
    } else {
        match dflash2.chain.validate() {
            Err(reason) => reason.to_string(),
            Ok(()) => return Ok(()),
        }
    };
    Err(BuildError::InvalidProgram { program: name.to_string(), reason })
}

fn build_program(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, proposer: Proposer, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm52TpModel, BuildError> {
    check_partition(&name, model, parallel, demand, proposer)?;
    let rank_count = u32::from(parallel.ep_size);
    let draft_tokens = proposer.draft_tokens();
    let path = attention_path(parallel, draft_tokens + 1);
    let mtp_mode = if let Proposer::Mtp(mtp) = proposer { mtp.mode } else { Glm52MtpMode::Off };
    let mut layout = kv_cache_layout(parallel.ep_size, mtp_mode);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
        let target = Target::new(model, rank_count, demand, &path);
        let draft = match proposer {
            Proposer::None => Draft::None,
            Proposer::Mtp(mtp) => {
                let first = MtpPass::new(model.num_layers as usize, model, rank_count, &mtp.first_demand, &path, &target);
                let recurrent = first.recurrent(model, &mtp.recurrent_demand, mtp.mode == Glm52MtpMode::FullIndex);
                Draft::Mtp(MtpDraft { first, recurrent, draft_tokens })
            }
            Proposer::Dflash2(dflash2) => {
                let draft = Dflash2Draft::new(&GLM53_DFLASH2, target.tensor_parallel.group, dflash2.draft_tokens, dflash2.sliding_window, &dflash2.chain);
                // vLLM allocates the draft's layers as full attention from the same pool; the window only limits what a query reads.
                layout = layout.clone().with_part(KvCachePart::per_token("dflash2_draft", draft.kv_bytes_per_token(), KvPrecision::of(draft.kv_dtype()))
                    .held_by(ModelRole::Draft).sharded(rank_count));
                Draft::Dflash2(Box::new(draft))
            }
        };
        Glm52 { target, draft }.forward();
    });
    let backends = match proposer {
        Proposer::Dflash2(dflash2) => Dflash2Draft::add_backends(&dflash2.chain, backend_defaults()),
        _ => backend_defaults(),
    };
    let forward = CompiledProgram::build(&recording, "forward", &name, folding, &backends, bridge)?;
    Ok(UnisonGlm52TpModel {
        name,
        forward,
        draft_tokens,
        block_draft: matches!(proposer, Proposer::Dflash2(_)),
        max_model_len: parallel.max_model_len,
        rank_count: parallel.ep_size,
        kv_cache_layout: layout,
    })
}

// ───────────────────────── Sim interface ─────────────────────────

/// Runs as [`IterwiseUnifiedModel`] when draft_tokens is 0, otherwise as [`SpeculativeUnifiedModel`].
pub struct UnisonGlm52TpModel {
    pub name: String,
    pub forward: CompiledProgram,
    pub draft_tokens: u32,
    /// DFlash2; otherwise MTP (when draft_tokens > 0).
    block_draft: bool,
    max_model_len: u32,
    rank_count: u16,
    kv_cache_layout: KvCacheLayout,
}

/// An empty iteration does not run (TP has a single group, so no empty rank has to run along).
fn only_group(batch: NormalizedBatch) -> Result<crate::model::glm52::vllm_rules::NormalizedGroup, String> {
    let group = batch.groups.into_iter().next().expect("normalize has checked that there is one group");
    if group.batch_tokens == 0 { Err("an iteration needs at least one token".to_string()) } else { Ok(group) }
}

impl UnisonGlm52TpModel {
    fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        Ok(group_batch(&only_group(normalize_input(input, self.rank_count, self.max_model_len)?)?, 1))
    }

    fn speculative_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        // With MTP a group's verify requests all have full width or all go to the prefill side; with DFlash2 only shortened ones do.
        let split = if self.block_draft { VerifyDecodeSplit::ByQueryLength } else { VerifyDecodeSplit::UniformQueryLength };
        let group = only_group(normalize_speculative_input(input, self.draft_tokens, self.max_model_len, split)?)?;
        let batch = group_batch(&group, self.draft_tokens + 1);
        if self.block_draft {
            return Ok(draft_batches(batch, &input.groups[0], self.draft_tokens));
        }
        if self.draft_tokens == 1 {
            return Ok(batch);
        }
        // At recurrent pass i each request is i tokens longer; the fold is priced once, at the mean of 1..=draft_tokens − 1, rounded up.
        Ok(batch.with_named_batch(RECURRENT_DRAFT, request_endpoint_batch(&group, self.draft_tokens.div_ceil(2), self.max_model_len)))
    }
}

fn valid<Batch>(name: &str, batch: Result<Batch, String>) -> Batch {
    batch.unwrap_or_else(|reason| panic!("{name}: {reason}"))
}

impl IterwiseUnifiedModel for UnisonGlm52TpModel {
    fn check_input(&self, input: &UnifiedArchInput) -> Result<(), String> {
        self.iteration_batch(input).map(drop)
    }
    fn eval_iter(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&valid(&self.name, self.iteration_batch(input)), slots, scratch)
    }
    fn eval_iter_with_inputs(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&valid(&self.name, self.iteration_batch(input)), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    fn gpus_per_replica(&self) -> u16 {
        self.rank_count
    }
    fn num_attn_dp_groups(&self) -> u16 {
        1
    }
    fn num_attn_shards(&self) -> u16 {
        self.rank_count
    }
}

impl SpeculativeUnifiedModel for UnisonGlm52TpModel {
    fn check_input(&self, input: &SpeculativeArchInput) -> Result<(), String> {
        self.speculative_batch(input).map(drop)
    }
    fn eval_speculative_iter(&self, input: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&valid(&self.name, self.speculative_batch(input)), slots, scratch)
    }
    fn eval_speculative_iter_with_inputs(&self, input: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&valid(&self.name, self.speculative_batch(input)), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    fn max_model_len(&self) -> u32 {
        self.max_model_len
    }
    /// DFlash2's mask queries take up scheduling budget.
    fn drafting_slots_per_request(&self) -> u32 {
        if self.block_draft { self.draft_tokens } else { 0 }
    }
    fn gpus_per_replica(&self) -> u16 {
        self.rank_count
    }
    fn num_attn_dp_groups(&self) -> u16 {
        1
    }
    fn num_attn_shards(&self) -> u16 {
        self.rank_count
    }
}
