//! Layer structure, forward, deployment, batch rules and backend settings, and the `IterwiseUnifiedModel` implementation.

use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::unison::model::deepseek_v4::config::{DeepseekV4ModelCfg, DeepseekV4VllmParallel};
use crate::contract::kv_layout::KvCacheLayout;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::*;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, Approximation, program, Tensor};
use crate::unison::op::{self, ExpertBlockRows, ExpertParallelGroup, GemmOutput, LocalExperts, MhcBoundary, MhcHeadWeights, MhcMix, StepLimits, StreamUpdate};

use super::attention::{fp8_linear, AttentionBlock, LayerRole, ROWS};
use crate::unison::model::deepseek_v4::config as deepseek_v4_config;

/// The batch of the busiest DP rank.
pub const CRITICAL_RANK: &str = "critical_rank";
/// Logits rows of the rank with the most requests.
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// The gathered rows expanded by selected expert: top_k copies of each row.
const ROUTED_ROWS: RowCountSource = RowCountSource::Named("routed_rows");
/// Upper end of the token grid the EP collectives are profiled on.
const COLLECTIVE_MAX_TOTAL_TOKENS: u32 = 8192;

// ───────────────────────── Deployment ─────────────────────────

/// DP attention + EP experts on the same number of ranks, inside one NVLink domain.
#[derive(Clone, Debug)]
pub struct Deployment {
    pub model: DeepseekV4ModelCfg,
    pub gpu_name: String,
    pub ranks: u32,
    pub serialize_streams: bool,
    pub max_num_batched_tokens: u32,
    /// The experts of the EP rank with the largest total popularity.
    pub experts: LocalExperts,
    /// Math constants that only appear in the recording.
    pub constants: ConfigConstants,
}

impl Deployment {
    pub fn new(model: &DeepseekV4ModelCfg, parallel: &DeepseekV4VllmParallel, routing: &RoutingDistribution) -> Result<Self, BuildError> {
        deepseek_v4_config::check_deployment(parallel, routing)?;
        Ok(Deployment {
            model: model.clone(),
            gpu_name: parallel.gpu_name.clone(),
            ranks: parallel.ep_size.into(),
            serialize_streams: parallel.serialize_streams,
            max_num_batched_tokens: parallel.max_num_batched_tokens,
            experts: LocalExperts { popularity_ppm: deepseek_v4_config::critical_contiguous_shard(routing.ppm(), parallel.ep_size.into()), top_k: model.top_k },
            constants: ConfigConstants::default(),
        })
    }

    pub fn with_constants(self, constants: ConfigConstants) -> Self {
        Deployment { constants, ..self }
    }

    fn layer_role(&self, layer: usize) -> LayerRole {
        let ratios = &self.model.compress_ratios;
        // Only layers with compressed KV reuse a chunk plan; a window-only layer always builds its own.
        LayerRole { compress_ratio: ratios[layer], builds_plan: ratios[layer] == 1 || !ratios[..layer].contains(&ratios[layer]) }
    }

    pub fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        let step = deepseek_v4_config::normalize_input(input, self.ranks as u16)?;
        let max_model_len = self.model.max_model_len;
        // A decode request's context includes this step's token.
        let decode_requests = step.attention.decode_kv_lens.iter()
            .map(|&resident| resident.checked_add(1).filter(|&context| context <= max_model_len).map(DecodeRequest::single).ok_or(format!("decode context after {resident} exceeds max_model_len")))
            .collect::<Result<Vec<_>, _>>()?;
        for &(queries, context) in &step.attention.prefill_query_context_pairs {
            if queries == 0 || context > max_model_len {
                return Err(format!("invalid prefill pair ({queries}, {context})"));
            }
        }
        let rows = step.local_tokens;
        let critical = IterationBatch {
            token_count: rows,
            padded_token_count: rows,
            request_count: (step.attention.prefill_query_context_pairs.len() + decode_requests.len()) as u32,
            prefill_chunk_pairs: step.attention.prefill_query_context_pairs.iter().map(|&(queries, context)| (context - queries, queries)).collect(),
            decode_requests,
            ..Default::default()
        }.with_row_count("projection_group_rows", rows.checked_mul(self.model.o_groups.get()).ok_or("projection group rows overflow u32")?);
        let ranks = step.per_rank_tokens.iter().map(|&tokens| IterationBatch { token_count: tokens, padded_token_count: tokens, ..Default::default() }).collect();
        Ok(IterationBatch::from_rank_batches(ranks)
            .with_named_batch(CRITICAL_RANK, critical)
            .with_row_count("routed_rows", step.gathered_tokens.checked_mul(self.model.top_k).ok_or("routed rows overflow u32")?)
            .with_row_count("logits_rows", step.logits_tokens))
    }

    fn backend_defaults(&self) -> BackendDefaults {
        BackendDefaults::new()
            .kind::<ElementwiseSpec>(&["torch"])
            .kind::<MhcPreRmsNormSpec>(deepseek_v4_config::MHC_BACKENDS)
            .kind::<MhcFusedPostPreRmsNormSpec>(deepseek_v4_config::MHC_BACKENDS)
            .kind::<MhcTerminalHeadSpec>(deepseek_v4_config::MHC_BACKENDS)
            .kind::<Fp8PerTokenGroupQuantSpec>(deepseek_v4_config::QUANT_BACKENDS)
            .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, deepseek_v4_config::GEMM_BACKENDS)
            .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
            .kind::<GemmFp32OutputSpec>(deepseek_v4_config::FP32_GEMM_BACKENDS)
            .kind::<QKvRmsNormSpec>(&["vllm_triton"])
            .kind::<QnormRopeKvInsertSpec>(&["vllm_cuda"])
            .call("attn.compress_store", &["vllm_cutedsl"])
            .call("attn.indexer.compress_store", &["vllm_triton"])
            .kind::<DsaIndexerQRopeQuantWeightFoldSpec>(&["vllm_cutedsl_fp8"])
            .kind::<DsaCompressedMqaLogitsPrefillSpec>(&["vllm_deepgemm_fp8"])
            .kind::<DsaCompressedTopkPrefillSpec>(&["vllm_cuda"])
            .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
            .kind::<DsaPersistentTopkDecodeSpec>(&["vllm_fork_cuda"])
            .kind::<CompressedSparseMlaPrefillSpec>(&["vllm_flashmla_bf16"])
            .kind::<CompressedSparseMlaDecodeSpec>(&["vllm_flashmla_fp8_cudagraph"])
            .kind::<InvRopeFp8QuantSpec>(&["vllm_triton"])
            .kind::<ClampedSwigluSpec>(deepseek_v4_config::CLAMPED_SWIGLU_BACKENDS)
            .kind::<MoeEpAllGatherSpec>(deepseek_v4_config::COLLECTIVE_BACKENDS)
            .kind::<MoeEpReduceScatterSpec>(deepseek_v4_config::COLLECTIVE_BACKENDS)
            .kind::<MoeTopkSoftplusSqrtSpec>(&["vllm_cuda"])
            .kind::<MoeAlignBlockSizeSpec>(&["vllm_cuda"])
            .kind::<Mxfp4MarlinMoeGemmSpec>(deepseek_v4_config::MARLIN_BACKENDS)
            .kind::<MoeSumSpec>(&["vllm_cuda"])
    }
}

// ───────────────────────── Layers ─────────────────────────

struct MoeBlock {
    swiglu_limit: Option<f64>,
    /// The first layers select experts by looking up the token ID.
    selects_by_token: bool,
    gate: Tensor,
    shared_gate_up: Tensor,
    shared_down: Tensor,
    expert_gate_up: Tensor,
    expert_down: Tensor,
}

struct DecoderLayer {
    attention_mhc: MhcBoundary,
    attention: AttentionBlock,
    ffn_mhc: MhcBoundary,
    ffn: MoeBlock,
}

struct DeepseekV4 {
    deployment: Deployment,
    layers: Vec<DecoderLayer>,
    head: MhcHeadWeights,
    lm_head: Tensor,
}

impl MoeBlock {
    fn new(name: &str, layer: u32, deployment: &Deployment) -> Self {
        let model = &deployment.model;
        let (hidden, intermediate) = (&model.hidden_size, &model.expert_intermediate);
        let shared_width = intermediate.clone() * model.num_shared_experts;
        let local_experts = Dim::lit(deployment.experts.popularity_ppm.len() as u32);
        let weight = |local: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("{name}.{local}.weight"), shape, dtype);
        MoeBlock {
            swiglu_limit: deployment.constants.swiglu_limit,
            selects_by_token: layer < deepseek_v4_config::NUM_HASH_LAYERS,
            gate: weight("gate", vec![model.num_experts.clone(), hidden.clone()], DType::Bf16),
            shared_gate_up: weight("shared.gate_up", vec![2 * shared_width.clone(), hidden.clone()], DType::Fp8E4m3),
            shared_down: weight("shared.down", vec![hidden.clone(), shared_width], DType::Fp8E4m3),
            expert_gate_up: weight("experts.gate_up", vec![local_experts.clone(), 2 * intermediate.clone(), hidden.clone()], DType::Mxfp4E2m1),
            expert_down: weight("experts.down", vec![local_experts, hidden.clone(), intermediate.clone()], DType::Mxfp4E2m1),
        }
    }

    fn shared_experts(&self, input: Tensor) -> Tensor {
        let gate_up = fp8_linear("ffn.shared.gate_up", input, self.shared_gate_up);
        let activated = op::clamped_swiglu("ffn.shared.swiglu", gate_up, self.shared_down.shape()[1].fixed().clone(), self.swiglu_limit);
        fp8_linear("ffn.shared.down", activated, self.shared_down)
    }

    /// One EP rank runs its own experts on all gathered rows and returns a partial output.
    fn routed_experts(&self, input: Tensor, router_logits: Tensor, deployment: &Deployment) -> Tensor {
        let (model, experts) = (&deployment.model, &deployment.experts);
        let (weights, ids) = op::sqrt_softplus_topk("ffn.select_experts", router_logits, experts.top_k, self.selects_by_token.then(|| model.vocab_size.get()));
        let blocks = op::moe_align_block_size("ffn.align_blocks", ids, model.num_experts.clone(), ExpertBlockRows::MarlinAverageLoad { local_experts: experts.popularity_ppm.len() as u32 });
        let gate_up = op::marlin_expert_fc1("ffn.expert_fc1", input, blocks, self.expert_gate_up, ROUTED_ROWS, experts);
        let activated = op::clamped_swiglu("ffn.expert_swiglu", gate_up, model.expert_intermediate.clone(), self.swiglu_limit);
        // fc2 writes only the local experts' positions, so the whole buffer is zeroed first.
        let output_row = vec![Dim::lit(experts.top_k), model.hidden_size.clone()];
        let outputs = op::row_stream("ffn.expert_output_zero", RowCountSource::GatheredTokens, &[], &[("output", output_row, DType::Bf16)])[0];
        op::marlin_expert_fc2("ffn.expert_fc2", activated, blocks, self.expert_down, outputs, experts);
        op::sum_expert_outputs("ffn.expert_sum", outputs, weights)
    }
}

impl DeepseekV4 {
    fn new(deployment: Deployment) -> Self {
        let model = &deployment.model;
        let limits = StepLimits { max_model_len: model.max_model_len, max_num_batched_tokens: deployment.max_num_batched_tokens };
        let hc_mult = Dim::lit(model.hc_mult);
        // The dtype of these projections in the checkpoint has not been checked.
        let boundary = |layer: u32, sublayer: &str| {
            MhcBoundary::declare(&format!("layers.{layer}"), sublayer, &format!("{sublayer}_norm"), &hc_mult, &model.hidden_size, None, &deployment.constants, StreamUpdate::InPlace)
        };
        let layers = (0..model.num_layers).map(|layer| DecoderLayer {
            attention_mhc: boundary(layer, "attn"),
            ffn_mhc: boundary(layer, "ffn"),
            attention: AttentionBlock::new(&format!("layers.{layer}.attention"), model, deployment.layer_role(layer as usize), limits, !deployment.serialize_streams),
            ffn: MoeBlock::new(&format!("layers.{layer}.ffn"), layer, &deployment),
        }).collect();
        let lm_head = dsl::parameter("lm_head.weight", vec![model.vocab_size.clone(), model.hidden_size.clone()], DType::Bf16);
        let head = MhcHeadWeights {
            projection: dsl::parameter("hc_head_fn", vec![hc_mult.clone(), hc_mult.clone() * model.hidden_size.clone()], DType::Fp32),
            scale: dsl::parameter("hc_head_scale", vec![Dim::lit(1)], DType::Fp32),
            base: dsl::parameter("hc_head_base", vec![hc_mult.clone()], DType::Fp32),
            norm: dsl::parameter("norm.weight", vec![model.hidden_size.clone()], DType::Bf16),
        };
        DeepseekV4 { deployment, layers, head, lm_head }
    }

    #[program("forward")]
    fn forward(&self) {
        let deployment = &self.deployment;
        let model = &deployment.model;
        let group = ExpertParallelGroup::new(deployment.ranks, Fabric::Nvlink, COLLECTIVE_MAX_TOTAL_TOKENS);
        // Tensors have the same shape on every rank, so only the busiest is recorded; collectives take their rows from each rank's batch.
        let every_rank = |tensor: Tensor| vec![tensor; deployment.ranks as usize];
        // Runs when any rank has work: if the busiest rank has no rows, no rank does.
        let runs = BatchPredicate::row_count_at_most(ROWS, 0).negated();
        // The residual streams after the embedding.
        let streams = dsl::on_batch(CRITICAL_RANK, || {
            let streams = dsl::input_port("residual_streams", op::residual_stream_shape(ROWS, Dim::lit(model.hc_mult), model.hidden_size.clone()), DType::Bf16, false);
            dsl::omitted_launch("embedding", &[streams], "looks the token ids up in the embedding table and expands them to the residual streams; not recorded");
            streams
        });

        // (output of the previous sublayer, mix coefficients for writing it back to the streams).
        let mut pending: Option<(Tensor, MhcMix)> = None;
        for (index, layer) in self.layers.iter().enumerate() {
            pending = Some(dsl::in_layer(index, || dsl::when(&runs, || {
                let (ffn_input, mix, router_logits) = dsl::on_batch(CRITICAL_RANK, || {
                    let (input, mix) = match pending {
                        None => op::mhc_pre_rms_norm("attn.mhc_pre", streams, &layer.attention_mhc),
                        Some((output, mix)) => {
                            let (_, input, mix) = op::mhc_fused_post_pre_rms_norm("attn.mhc_post_pre", output, streams, mix, &layer.attention_mhc);
                            (input, mix)
                        }
                    };
                    let attended = layer.attention.forward(input);
                    let (_, input, mix) = op::mhc_fused_post_pre_rms_norm("ffn.mhc_post_pre", attended, streams, mix, &layer.ffn_mhc);
                    (input, mix, op::router_gate("ffn.gate", input, layer.ffn.gate))
                });
                let ffn_input = dsl::one_rank_for_all("busiest_rank", ffn_input, Approximation::PriceOnly("every rank runs its own attention and FFN input; only the busiest rank is priced"));
                let (gathered, gathered_logits) = op::moe_ep_all_gather("ffn.dispatch", &every_rank(ffn_input), &every_rank(router_logits), &group);
                let shared = dsl::on_batch(CRITICAL_RANK, || layer.ffn.shared_experts(ffn_input));
                let partial = layer.ffn.routed_experts(gathered, gathered_logits, deployment);
                let routed = op::moe_ep_reduce_scatter("ffn.combine", &every_rank(partial), ROWS, &group)[0];
                // Combine gives every rank an output; the one taken stands for the busiest rank's own rows.
                (dsl::on_batch(CRITICAL_RANK, || op::add("ffn.add_shared", shared, dsl::view_with_rows(routed, ROWS, "ffn.routed_rows"))), mix)
            })));
        }

        // Only the last row of each request is computed.
        let logits = dsl::when(&BatchPredicate::row_count_at_most(LOGITS_ROWS, 0).negated(), || {
            let last = |tensor: Tensor, local: &str| dsl::view_with_rows(tensor, LOGITS_ROWS, local);
            let (output, mix) = pending.expect("the model has layers");
            let mix = MhcMix { post: last(mix.post, "head.post_mix"), comb: last(mix.comb, "head.comb_mix") };
            let hidden = op::mhc_terminal_head("head.mhc", last(output, "head.pending"), last(streams, "head.streams"), mix, &self.head, &deployment.constants);
            op::gemm("head.lm_head", hidden, self.lm_head.transposed(), GemmOutput::New)
        });
        dsl::output_port("logits", vec![logits]);
    }
}

// ───────────────────────── Compile and evaluate ─────────────────────────

pub struct DeepseekV4Model {
    pub deployment: Deployment,
    pub compiled: CompiledProgram,
    kv_cache_layout: KvCacheLayout,
}

impl DeepseekV4Model {
    pub fn build(name: &str, deployment: Deployment, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let recording = dsl::record(&deployment.gpu_name, || {
            dsl::provide_row_counts(&[LOGITS_ROWS, ROUTED_ROWS, super::attention::PROJECTION_GROUP_ROWS]);
            DeepseekV4::new(deployment.clone()).forward();
        });
        let compiled = CompiledProgram::build(&recording, "forward", name, LayerFolding::AllIdentical, &deployment.backend_defaults(), bridge)?;
        Ok(DeepseekV4Model { kv_cache_layout: deepseek_v4_config::kv_cache_layout(&deployment.model), deployment, compiled })
    }

    pub(super) fn valid_batch(&self, input: &UnifiedArchInput) -> IterationBatch {
        self.deployment.iteration_batch(input).unwrap_or_else(|reason| panic!("invalid DeepSeek V4 input: {reason}"))
    }
}

impl IterwiseUnifiedModel for DeepseekV4Model {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.deployment.iteration_batch(batch).map(|_| ())
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.compiled.eval(&self.valid_batch(batch), slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.compiled.eval_with_inputs(&self.valid_batch(batch), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.compiled.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.deployment.ranks as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.deployment.ranks as u16
    }

    fn num_attn_shards(&self) -> u16 {
        1
    }
}
