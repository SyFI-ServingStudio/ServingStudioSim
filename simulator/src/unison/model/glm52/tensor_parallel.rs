//! GLM-5.2 NVFP4，TP = EP：`arch/glm52_vllm_nvfp4_dsa_moe.rs` 的 DSL 版本。每个 GPU 有全部行、切头和专家，每个子层末尾 all-reduce。
//!
//! ```text
//! embedding → all-reduce → 78 层（attention → all-reduce+norm → dense FFN 或 router、共享 ∥ routed 专家 → all-reduce）→ final norm → lm_head
//! 投机时再加一种 proposer：
//!   MTP 层：对全部行跑一次（填自己的 KV），再对每个请求一行递推 draft_tokens − 1 次
//!   DFlash2：单独的 draft checkpoint，和 target 用同一个 TP 组，一次算完整块（GLM-5.3，`arch/glm53_vllm_nvfp4_dsa_moe_dflash2.rs`）
//! ```
//! 各 rank 做同样的事（routed experts 除外，按负载排名），墙钟取最慢的 rank，所以每段是一个 `dsl::per_rank` 区域。

use std::ops::Range;

use crate::contract::{IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::unison::model::glm52::vllm_rules::{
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
use crate::unison::model::dflash2_draft::{draft_batches, Dflash2Draft, Dflash2DraftChain};
use crate::unison::op::{self, AllReduceNormNames, CommunicationGroup, GemmOutput};
use crate::unison::model::dflash2_draft::checkpoint::GLM53_DFLASH2;

use super::attention::{AttentionKernels, AttentionPath, SelectedTokens, SparseMlaBlock};
use super::batch::{group_batch, request_endpoint_batch, ATTENTION, LOGITS_ROWS};
use super::ffn::{routing, ExpertSplit, MoeWeights, SwigluMlp};
use super::mtp::MtpEnds;

/// 递推的那几次 MTP：每个请求一行。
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

/// vLLM 的 GLM-5.2 NVFP4 图里和切法无关的 backend。separate_shared_experts：共享专家是单独的几次发射（MegaMoE 时不是）。
pub fn common_backends(separate_shared_experts: bool) -> BackendDefaults {
    with_torch_linear(common_backends_by_kind(&["flashinfer_trtllm_fp8"]), if separate_shared_experts { &MOE_LINEAR_CALLS } else { &MOE_LINEAR_CALLS[..1] })
}

const MOE_LINEAR_CALLS: [&str; 3] = ["moe.router", "moe.shared_experts.gate_up", "moe.shared_experts.down"];

/// 只按 kernel 种类给的那些。sparse_attention 是 decode 的稀疏 attention kernel。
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

/// 没量化的 router 和共享专家在 vLLM 自带的 Torch / CUDA 环境里跑 F.linear。
fn with_torch_linear(backends: BackendDefaults, calls: &[&str]) -> BackendDefaults {
    calls.iter().fold(backends, |backends, name| backends.call(name, &["torch_linear_vllm"]))
}

/// 一个流水线 stage 的表：没有集合通信。
pub fn single_gpu_backends(has_moe: bool) -> BackendDefaults {
    if has_moe { backend_defaults() } else { rank_local_backends() }
}

pub enum FeedForward {
    Dense(SwigluMlp),
    Moe(MoeWeights),
}

/// 一个 decoder 层：两个子层的权重。attention 的输入 norm 在 attention 块里。
pub struct DecoderLayer {
    pub attention: SparseMlaBlock,
    pub post_attention_norm: Tensor,
    pub feed_forward: FeedForward,
}

impl DecoderLayer {
    pub fn norm_weight(layer: usize, model: &Glm52ModelCfg) -> Tensor {
        dsl::parameter(&format!("layers.{layer}.post_attention_norm.weight"), vec![model.hidden_dim.clone()], DType::Bf16)
    }

    /// 主体的一层：checkpoint 的层表决定 dense / sparse、自己算 top-k 还是共享前一层的。头数、dense 和共享专家的宽度按
    /// path.tensor_parallel_size 切，专家分到 expert_rank_count 个 rank。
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

/// 残差流和最近一个子层的输出（下一个 norm 的那次发射才把它加进残差流）。
#[derive(Clone, Copy)]
pub struct Hidden {
    pub sublayer_output: Tensor,
    pub residual: Tensor,
}

/// TP 组：每个 GPU 有全部行。
#[derive(Clone, Copy)]
struct TensorParallel {
    group: CommunicationGroup,
}

impl TensorParallel {
    fn rank_count(&self) -> u32 {
        self.group.rank_count
    }

    /// 每个 rank 做同样的事，返回一个 rank 的输出。
    fn each_rank<Output: dsl::Stash>(&self, region: impl FnMut(u32) -> Output) -> Output {
        dsl::own_rank("tensor_parallel_ranks", dsl::per_rank(self.rank_count(), region))
    }

    /// 一个 rank 时没有集合通信。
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
        // attention 按 verify 的整个宽度发射，这里回到真实的行。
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

/// MTP 的一次前向：拼输入 → bf16 的 sparse 层 → 采样头。
struct MtpPass {
    ends: MtpEnds,
    layer: DecoderLayer,
}

impl MtpPass {
    fn new(layer: usize, model: &Glm52ModelCfg, rank_count: u32, demand: &ExpertDemand, computes_index: bool, path: &AttentionPath, lm_head: Tensor) -> Self {
        MtpPass {
            ends: MtpEnds::new(layer, model, DType::Bf16, lm_head),
            layer: DecoderLayer {
                attention: SparseMlaBlock::new(layer, model, computes_index, path),
                post_attention_norm: DecoderLayer::norm_weight(layer, model),
                feed_forward: FeedForward::Moe(MoeWeights::new(layer, model, routing(model, demand), ExpertSplit::ByExpert { rank_count }, rank_count, DType::Bf16, DType::Bf16)),
            },
        }
    }

    /// previous_hidden: 前一次前向的 hidden。只有每个请求的最后一行进采样头。返回这一次的 hidden（没有归一化）。
    fn forward(&self, tensor_parallel: &TensorParallel, previous_hidden: Tensor, selected: &mut Option<SelectedTokens>) -> Tensor {
        let combined = tensor_parallel.each_rank(|_| self.ends.combine_inputs(previous_hidden));
        let hidden = tensor_parallel.layer(&self.layer, Hidden { sublayer_output: combined, residual: combined }, selected);
        tensor_parallel.each_rank(|_| self.ends.logits(hidden));
        hidden.sublayer_output
    }
}

struct MtpDraft {
    /// 第一次对这一迭代的全部行跑。
    first: MtpPass,
    /// 之后每次每个请求一行。几次的图和形状相同，只差上下文长了几个 token，都按平均的那次计价，编译时折成一份。
    recurrent: Vec<MtpPass>,
}

/// 目标模型：78 层加输出头。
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

    /// 返回末层归一化之后的 hidden [Tokens, hidden] 和 logits。
    pub fn forward(&self) -> (Tensor, Tensor) {
        let hidden = self.forward_layers(0..self.layers.len(), self.embed(), &mut None);
        self.output_head(hidden)
    }

    /// 流水线的一段。中间的 stage 从端口收残差流和还没加进去的子层输出；第一层共享 top-k 时还收上一段选好的下标。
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
            // 每个请求只接着跑它的最后一行；共享的下标也取那一行。
            let last_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::Tokens, name);
            let hidden = last_rows(hidden, "mtp.last_hidden");
            let first = selected.expect("第一次 MTP 前向自己算 top-k");
            let mut selected = Some(SelectedTokens { indices: dsl::on_batch(ATTENTION, || last_rows(first.indices, "mtp.last_selected_tokens")), ..first });
            draft.recurrent.iter().enumerate().fold(hidden, |hidden, (step, pass)| {
                dsl::in_layer(first_layer + 1 + step, || pass.forward(&tensor_parallel, hidden, &mut selected))
            })
        });
    }
}

/// 投机部署：MTP 每次 draft 几个 token，各次前向的专家需求。
#[derive(Clone)]
pub struct MtpDeployment {
    pub draft_tokens: u32,
    /// 第一次总是自己算 top-k；IndexShare 时递推的几次共享它的。
    pub mode: Glm52MtpMode,
    /// 第一次前向，每个请求 draft_tokens + 1 个连续行。
    pub first_demand: ExpertDemand,
    /// 递推的几次，每个请求一行。
    pub recurrent_demand: ExpertDemand,
}

/// DFlash2 投机部署（GLM-5.3 的 draft checkpoint）。
#[derive(Clone)]
pub struct Dflash2Deployment {
    pub draft_tokens: u32,
    /// draft 每层最多看多长的上下文。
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

fn check_partition(name: &str, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel) -> Result<(), BuildError> {
    let rank_count = u32::from(parallel.ep_size);
    let divisions = [("专家", model.num_experts.get()), ("attention 头", model.num_attention_heads.get()), ("vocab", model.vocab_size.get()),
        ("dense 宽度", model.dense_intermediate_dim.get()), ("共享专家宽度", model.moe_intermediate_dim.get() * model.num_shared_experts)];
    let reason = match divisions.iter().find(|(_, value)| rank_count < 2 || value % rank_count != 0) {
        Some((what, value)) => format!("{what} {value} 不能按 ep_size {rank_count} 切（至少 2）"),
        None if parallel.max_model_len == 0 || parallel.max_model_len > model.max_context.get() => format!("max_model_len {} 超出 checkpoint 的范围", parallel.max_model_len),
        // 融合的 all-reduce 只在几个 TP 上测过，别的没有 profile 行可查。
        None => match fused_all_reduce_refusal(FUSED_ALL_REDUCE_BACKENDS, &parallel.gpu_name, rank_count) {
            Some(reason) => reason,
            None => return Ok(()),
        },
    };
    Err(BuildError::InvalidProgram { program: name.to_string(), reason })
}

/// 不投机的部署：每个 decode 请求一行。
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<UnisonGlm52TpModel, BuildError> {
    build_program(name, model, parallel, demand, Proposer::None, folding, bridge)
}

/// 带 MTP 投机的部署。demand 是主体 75 个 sparse 层的，每个请求 draft_tokens + 1 个连续行。
pub fn build_speculative(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, mtp: &MtpDeployment, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm52TpModel, BuildError> {
    if mtp.draft_tokens == 0 || mtp.mode == Glm52MtpMode::Off {
        return Err(BuildError::InvalidProgram { program: name, reason: "MTP 投机要 draft_tokens > 0 且开着 MTP 层".to_string() });
    }
    build_program(name, model, parallel, demand, Proposer::Mtp(mtp), folding, bridge)
}

/// 带 DFlash2 投机的部署。demand 同 [`build_speculative`]。
pub fn build_dflash2(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4DsaMoeParallel, demand: &ExpertDemand, dflash2: &Dflash2Deployment, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm52TpModel, BuildError> {
    check_dflash2(&name, dflash2)?;
    build_program(name, model, parallel, demand, Proposer::Dflash2(dflash2), folding, bridge)
}

/// draft_tokens 不限于 checkpoint 的块长（同原 arch）。
pub fn check_dflash2(name: &str, dflash2: &Dflash2Deployment) -> Result<(), BuildError> {
    let reason = if dflash2.draft_tokens == 0 || dflash2.sliding_window == 0 {
        "DFlash2 的 draft_tokens 和 sliding_window 都要大于 0".to_string()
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
    check_partition(&name, model, parallel)?;
    let rank_count = u32::from(parallel.ep_size);
    let draft_tokens = proposer.draft_tokens();
    let path = attention_path(parallel, draft_tokens + 1);
    let mtp_mode = if let Proposer::Mtp(mtp) = proposer { mtp.mode } else { Glm52MtpMode::Off };
    let mut layout = kv_cache_layout(parallel.ep_size, mtp_mode);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
        let target = Target::new(model, rank_count, demand, &path);
        let lm_head = target.lm_head;
        let first_layer = model.num_layers as usize;
        let draft = match proposer {
            Proposer::None => Draft::None,
            Proposer::Mtp(mtp) => Draft::Mtp(MtpDraft {
            first: MtpPass::new(first_layer, model, rank_count, &mtp.first_demand, true, &path, lm_head),
            recurrent: (1..mtp.draft_tokens).map(|step| {
                MtpPass::new(first_layer + step as usize, model, rank_count, &mtp.recurrent_demand, mtp.mode == Glm52MtpMode::FullIndex, &attention_path(parallel, 1), lm_head)
            }).collect(),
            }),
            Proposer::Dflash2(dflash2) => {
                let draft = Dflash2Draft::new(&GLM53_DFLASH2, target.tensor_parallel.group, dflash2.draft_tokens, dflash2.sliding_window, &dflash2.chain);
                // vLLM 把 draft 的层按 full attention 从同一个池里分配，窗口只限制每个 query 读多少。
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

// ───────────────────────── 接到 Sim ─────────────────────────

/// draft_tokens 为 0 时按 [`IterwiseUnifiedModel`] 跑，否则按 [`SpeculativeUnifiedModel`] 跑。
pub struct UnisonGlm52TpModel {
    pub name: String,
    pub forward: CompiledProgram,
    pub draft_tokens: u32,
    /// DFlash2；否则（draft_tokens > 0 时）是 MTP。
    block_draft: bool,
    max_model_len: u32,
    rank_count: u16,
    kv_cache_layout: KvCacheLayout,
}

/// 空迭代不跑（TP 只有一个组，没有需要跟着跑的空 rank）。
fn only_group(batch: NormalizedBatch) -> Result<crate::unison::model::glm52::vllm_rules::NormalizedGroup, String> {
    let group = batch.groups.into_iter().next().expect("normalize 检查过只有一个组");
    if group.batch_tokens == 0 { Err("一次迭代至少一个 token".to_string()) } else { Ok(group) }
}

impl UnisonGlm52TpModel {
    fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        Ok(group_batch(&only_group(normalize_input(input, self.rank_count, self.max_model_len)?)?, 1))
    }

    fn speculative_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        // MTP 部署里一组的 verify 要么都是整个宽度，要么都归到 prefill 那边；DFlash2 部署只把被裁短的请求归过去（同原 arch）。
        let split = if self.block_draft { VerifyDecodeSplit::ByQueryLength } else { VerifyDecodeSplit::UniformQueryLength };
        let group = only_group(normalize_speculative_input(input, self.draft_tokens, self.max_model_len, split)?)?;
        let batch = group_batch(&group, self.draft_tokens + 1);
        if self.block_draft {
            return Ok(draft_batches(batch, &input.groups[0], self.draft_tokens));
        }
        if self.draft_tokens == 1 {
            return Ok(batch);
        }
        // 第 i 次递推时每个请求已经多了 i 个 token；折叠成一次计价，取 1..=draft_tokens − 1 的平均（上取整）。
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
    /// DFlash2 的 mask query 占调度预算。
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
