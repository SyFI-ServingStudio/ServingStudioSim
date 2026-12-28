//! MiniMax-M4 (the MSA v2 release, see `model/config/minimax_m4.README.md`), target alone or with the DSpark block proposer.
//!
//! One network ([`model`]) covers every attention placement ([`AttentionPlacement`]) and both decoding modes. The engine rules are in
//! [`batch`], attention in [`attention`], the dense FFN and MegaMoE in [`ffn`], the draft in [`dspark_draft`](super::dspark_draft).
//!
//! - [`LayerFolding`] decides how layers fold; `AllIdentical` puts layer 0 in one group with the other dense layers.
//! - `op::fastest` chooses between fused and separate kernels; a path with a missing row in profile.db cannot win.
//! - with the K/V cache in host memory ([`host_kv`]), a step that also read prefixes from the host tiers under TP is rejected.

pub(crate) mod attention;
mod batch;
pub mod config;
mod ffn;
mod host_kv;
mod model;
pub mod official;
pub mod pipeline;
pub mod weights;
#[cfg(test)]
mod tests;

use std::ops::Range;

use crate::contract::{
    IterwiseUnifiedModel, KvHostOffload, PrefixRedistribution, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput,
    SpeculativeUnifiedModel, UnifiedArchInput,
};
use crate::unison::op::hisparse::HisparseConfig;
use crate::contract::kv_layout::{KvCacheLayout, KvGrowth, ModelRole};
use crate::unison::model::minimax_m4::config::{AttentionPlacement, AttentionPrologue, MinimaxM4ModelCfg, MinimaxM4Parallel, kv_cache_layout_placed};
use crate::unison::model::minimax_m4::weights::{MinimaxM4WeightPlacement, dspark_draft_weights};
use crate::contract::weight_layout::WeightLayout;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{
    AllReduceFusionSpec, AllReduceSpec, CompressStatePrefillSpec, CuteGemmRsSpec, DeepSelectTopkSpec, ElementwiseSpec, FixedCollectiveSpec,
    FlashinferAttnRectSpec, FusedAgGemmSpec, FusedBlockIndexerPrefillSpec, FusedNormRopeCastSpec, MegaGateSpec, MegaMoeSpec, MoeEpReduceScatterSpec,
    QkNormRopeFp8KvWritePooledIndexSpec, QkNormRopeFp8KvWriteSpec, ResidualRmsNormSpec, RmsNormMxfp8Spec, RmsNormSpec, RowAllGatherSpec, SiluAndMulSpec,
    SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl;
use crate::unison::model::dspark_draft::{DsparkDraft, DsparkConfig, check_draft};
use crate::unison::op::AllReducePath;
use crate::unison::model::minimax_m4::attention::IndexerSplit;

use self::batch::BatchRules;
use self::host_kv::HostKv;
use self::model::{Deployment, MinimaxM4};

/// Candidate backends of each kernel: from `parallel.backends`, the rest hard-coded here.
/// `samples`: whether sampling follows the recorded layers (in a pipeline, only in the last stage).
fn backend_defaults(parallel: &MinimaxM4Parallel, samples: bool) -> BackendDefaults {
    let backends = &parallel.backends;
    let mut defaults = BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Mxfp8E4m3, &backends.mxfp8_gemm)
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &backends.bf16_gemm)
        .kind::<ElementwiseSpec>(&backends.elementwise)
        .kind::<ResidualRmsNormSpec>(&backends.attn_residual_norm)
        .kind::<SiluAndMulSpec>(&backends.act)
        .kind::<RowAllGatherSpec>(&backends.sp_collective)
        .kind::<MoeEpReduceScatterSpec>(&backends.sp_collective)
        .kind::<FusedAgGemmSpec>(&backends.fused_ag_gemm)
        .kind::<CuteGemmRsSpec>(&backends.cute_gemm_rs)
        .kind::<FixedCollectiveSpec>(&["nccl"])
        .kind::<QkNormRopeFp8KvWriteSpec>(&backends.qk_glue)
        .kind::<QkNormRopeFp8KvWritePooledIndexSpec>(&backends.attn_prologue)
        .kind::<CompressStatePrefillSpec>(&backends.indexer_kv)
        .kind::<FusedNormRopeCastSpec>(&backends.indexer_kv)
        .kind::<FusedBlockIndexerPrefillSpec>(&["persistent_tiles", "msa2_official_q4kv4"])
        .kind::<DeepSelectTopkSpec>(&backends.candidate_topk)
        .call("attn_prefill", &backends.sparse_attn_prefill)
        // For the in_norm of a single-rank projection group and the MoE's post_norm.
        .kind::<RmsNormMxfp8Spec>(&backends.post_norm_nvfp4)
        .kind::<MegaGateSpec>(&backends.mega_gate)
        .kind::<MegaMoeSpec>(&backends.mega_moe_nvfp4)
        .kind::<RmsNormSpec>(&backends.norm)
        .kind::<FlashinferAttnRectSpec>(&["vllm_fa4_split32"])
        .kind::<AllReduceFusionSpec>(&["flashinfer_mnnvl"])
        .kind::<AllReduceSpec>(&["nccl"]);
    if samples {
        defaults = defaults.call("final_norm", &backends.norm).call("batch_sharded_sample", &["torch_vllm"]);
    }
    if parallel.tp_size == 1 && parallel.attention == AttentionPlacement::HeadParallel {
        defaults = defaults.call("in_norm", &backends.attn_in_norm_mxfp8);
    }
    if parallel.attention != AttentionPlacement::ContextParallel {
        defaults = defaults.call("attn_decode", &backends.sparse_attn_decode);
    }
    if parallel.attention_prologue == AttentionPrologue::Separate {
        defaults = defaults.call("index_key_compress_decode", &backends.indexer_elementwise);
    }
    if matches!(parallel.attention, AttentionPlacement::DecodeContextParallel { .. }) {
        defaults = defaults.call("combine", &backends.indexer_elementwise);
    }
    defaults
}

/// The compiled M4. Runs as [`IterwiseUnifiedModel`] when draft_tokens = 0, otherwise as [`SpeculativeUnifiedModel`].
pub struct UnisonMinimaxM4Model {
    pub name: String,
    rules: BatchRules,
    /// What the GPU keeps.
    kv_cache_layout: KvCacheLayout,
    host_kv: Option<HostKv>,
    weights: WeightLayout,
    forward: CompiledProgram,
}

/// `hisparse` moves the K/V cache to host memory ([`host_kv`]).
#[allow(clippy::too_many_arguments)]
pub fn build(name: String, model: &MinimaxM4ModelCfg, draft_config: &DsparkConfig, parallel: MinimaxM4Parallel, demand: &ExpertDemand,
    hisparse: Option<HisparseConfig>, folding: LayerFolding, bridge: &PerfApiBridge) -> Result<UnisonMinimaxM4Model, BuildError> {
    build_layers(name, model, draft_config, parallel, demand, hisparse, 0..model.num_hidden_layers, folding, bridge)
}

/// The model of `layers` alone, with their share of the target's cache.
#[allow(clippy::too_many_arguments)]
fn build_layers(name: String, model: &MinimaxM4ModelCfg, draft_config: &DsparkConfig, parallel: MinimaxM4Parallel, demand: &ExpertDemand,
    hisparse: Option<HisparseConfig>, layers: Range<u32>, folding: LayerFolding, bridge: &PerfApiBridge) -> Result<UnisonMinimaxM4Model, BuildError> {
    let invalid = |reason| BuildError::InvalidProgram { program: name.clone(), reason };
    check_deployment(model, draft_config, &parallel, demand).map_err(invalid)?;
    let drafting = parallel.draft_tokens > 0;
    let decode_context_parallel = matches!(parallel.attention, AttentionPlacement::DecodeContextParallel { .. });
    let mut kv_cache_layout = kv_cache_layout_placed(model, draft_config, parallel.attn_shards(), decode_context_parallel);
    if !drafting {
        kv_cache_layout.parts.retain(|part| part.model != ModelRole::Draft);
    }
    for part in kv_cache_layout.parts.iter_mut().filter(|part| part.model != ModelRole::Draft) {
        part.bytes_per_entry = part.bytes_per_entry / u64::from(model.num_hidden_layers) * u64::from(layers.end - layers.start);
    }
    let host_kv = hisparse.map(|config| HostKv::new(model, parallel.attention, config, &kv_cache_layout)).transpose().map_err(invalid)?;
    let deployment = Deployment::new(model, &parallel, host_kv.clone());
    let (tensor_parallel_size, data_parallel_size) = (deployment.tensor_parallel_size, deployment.data_parallel_size);
    let redundant = parallel.expert_placement.num_slots(model.n_routed_experts as usize) as u32 - model.n_routed_experts;
    let mut weights = model.weight_layout(&MinimaxM4WeightPlacement::tp_dp(tensor_parallel_size, data_parallel_size).redundant(redundant));
    if drafting {
        weights = weights.with_draft(dspark_draft_weights(draft_config, tensor_parallel_size, data_parallel_size));
    }
    let forward = compile_layers(&name, &deployment, draft_config, demand, layers, &kv_cache_layout, folding, bridge)?;
    if let Some(host_kv) = &host_kv {
        kv_cache_layout = host_kv.device_layout(&kv_cache_layout);
    }
    let rules = BatchRules {
        block_tokens: model.sparse_block_size,
        selected_blocks: model.sparse_topk_blocks,
        index_pool_tokens: model.index_compress_ratio,
        draft_window: draft_config.sliding_window,
        kv_in_host_memory: host_kv.is_some(),
        parallel,
    };
    Ok(UnisonMinimaxM4Model { name, rules, kv_cache_layout, host_kv, weights, forward })
}

/// Records and compiles a range of layers: the embedding goes with layer 0, sampling and the draft with the last layer.
#[allow(clippy::too_many_arguments)]
fn compile_layers(name: &str, deployment: &Deployment, draft_config: &DsparkConfig, demand: &ExpertDemand, layers: Range<u32>, kv_cache_layout: &KvCacheLayout,
    folding: LayerFolding, bridge: &PerfApiBridge) -> Result<CompiledProgram, BuildError> {
    let parallel = &deployment.parallel;
    let samples = layers.end == deployment.model.num_hidden_layers;
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(crate::unison::model::dspark_draft::PROVIDED_ROW_COUNTS);
        let draft = (parallel.draft_tokens > 0).then(|| {
            let path = if parallel.draft_nccl_all_reduce { AllReducePath::Nccl } else { AllReducePath::FusionThenNccl { max_rows: parallel.max_step_rows() } };
            DsparkDraft::new(draft_config, parallel.draft_tokens, deployment.group(), path)
        });
        let redistributed_cache = (parallel.prefix_redistribution() != PrefixRedistribution::None).then(|| kv_cache_layout.parts.clone());
        MinimaxM4::new(deployment.clone(), demand, layers, draft_config.num_aux_layers, draft, redistributed_cache).forward();
    });
    CompiledProgram::build(&recording, "forward", name, folding, &backend_defaults(parallel, samples), bridge)
}

/// Rejects deployments the model cannot run.
fn check_deployment(model: &MinimaxM4ModelCfg, draft: &DsparkConfig, parallel: &MinimaxM4Parallel, demand: &ExpertDemand) -> Result<(), String> {
    let (tp, dp) = (u32::from(parallel.tp_size), u32::from(parallel.dp_size));
    if tp == 0 || dp == 0 {
        return Err(format!("tp_size ({tp}) and dp_size ({dp}) must be >= 1"));
    }
    let ranks = tp * dp;
    match parallel.attention {
        AttentionPlacement::HeadParallel => {}
        AttentionPlacement::RequestOwned if tp < 2 => return Err(format!("owner attention shards W_q / W_o over a projection group of >= 2 ranks, got tp {tp}")),
        AttentionPlacement::RequestOwned => {}
        AttentionPlacement::DecodeContextParallel { .. } => {
            if dp != 1 || tp < 2 {
                return Err(format!("decode context parallelism shards attention over one group of >= 2 ranks, got tp {tp} x dp {dp}"));
            }
            // Each rank stores only its own index blocks; the fused prologue writes every new key on every rank, which does not fit.
            if parallel.attention_prologue == AttentionPrologue::Fused {
                return Err("attention_prologue = fused is not available with attention_placement = dcp".into());
            }
        }
        AttentionPlacement::ContextParallel => {
            if ranks < 2 || parallel.draft_tokens != 0 {
                return Err(format!("context-parallel prefill splits rows over >= 2 ranks and runs the target alone, got {ranks} rank(s) and {} draft tokens", parallel.draft_tokens));
            }
        }
    }
    if parallel.indexer_split != IndexerSplit::Replicated && parallel.attention != AttentionPlacement::HeadParallel {
        return Err("indexer_split applies to head-parallel attention only".into());
    }
    for (what, width) in [("num_attention_heads", model.num_attention_heads), ("intermediate_size", model.intermediate_size), ("vocab_size", model.vocab_size)] {
        if width % tp != 0 {
            return Err(format!("{what} {width} must divide by TP {tp}"));
        }
    }
    let slots = parallel.expert_placement.num_slots(model.n_routed_experts as usize) as u32;
    if slots % ranks != 0 {
        return Err(format!("{slots} physical expert slots must split over {ranks} EP ranks"));
    }
    if demand.num_experts() != model.n_routed_experts as usize {
        return Err(format!("expert demand covers {} experts, expected {}", demand.num_experts(), model.n_routed_experts));
    }
    if parallel.draft_tokens == 0 {
        return Ok(());
    }
    check_draft(draft, parallel.draft_tokens, tp)
}

/// Plain decoding as a speculative input with draft_tokens = 0: one row per decode request.
fn without_drafts(input: &UnifiedArchInput) -> SpeculativeArchInput {
    let groups = input.groups.iter()
        .map(|group| SpeculativeArchGroupInput {
            batch_tokens: group.batch_tokens,
            prefill_tokens: group.prefill_tokens,
            decode_tokens: group.decode_tokens,
            prefill_chunk_pairs: group.prefill_chunk_pairs.clone(),
            decode_requests: group.decode_kv_lens.iter().map(|&kv_len| SpeculativeDecodeInput { kv_len, query_len: 1, committed_rows: 1 }).collect(),
            total_kv_len: group.total_kv_len,
        })
        .collect();
    SpeculativeArchInput { draft_tokens: 0, groups, tokens_per_source_rank: input.tokens_per_source_rank.clone(), dsa_cp: Vec::new() }
}

impl UnisonMinimaxM4Model {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    fn iterwise_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        if self.rules.parallel.draft_tokens != 0 {
            return Err("the target-only face runs a model built with draft_tokens 0".into());
        }
        if self.rules.parallel.attention == AttentionPlacement::ContextParallel {
            return self.rules.context_parallel(input);
        }
        self.rules.with_tier_reads(&without_drafts(input), &input.redistributed_prefix_tokens)
    }
}

impl IterwiseUnifiedModel for UnisonMinimaxM4Model {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.iterwise_batch(batch).map(|_| ())
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.iterwise_batch(batch).expect("invalid MiniMax-M4 target input"), slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.iterwise_batch(batch).expect("invalid MiniMax-M4 target input"), slots, scratch, inputs)
    }

    fn prefix_redistribution(&self) -> PrefixRedistribution {
        self.rules.parallel.prefix_redistribution()
    }

    /// The cap on selected blocks and the filled index windows make the necessary work depend on each request's context.
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        Some(self.weights.clone())
    }

    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        self.host_kv.as_ref().map(|host_kv| host_kv.offload)
    }

    fn gpus_per_replica(&self) -> u16 {
        self.rules.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.rules.parallel.attn_dp_groups()
    }

    fn num_attn_shards(&self) -> u16 {
        self.rules.parallel.attn_shards()
    }
}

impl SpeculativeUnifiedModel for UnisonMinimaxM4Model {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.rules.speculative(batch).map(|_| ())
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.rules.speculative(batch).expect("invalid MiniMax-M4 input"), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.rules.speculative(batch).expect("invalid MiniMax-M4 input"), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    /// A PD decode receiver builds the draft's sliding window itself (prefill does not send it): one full window per request.
    fn handoff_receiver_layout(&self) -> KvCacheLayout {
        let mut layout = self.kv_cache_layout.clone();
        if let Some(host_kv) = &self.host_kv {
            // The context's K/V lands in host memory, which holds every token.
            layout = layout.with_part(host_kv.offloaded_part.clone());
        }
        for part in &mut layout.parts {
            if let (ModelRole::Draft, KvGrowth::SlidingWindow { window_tokens }) = (part.model, part.growth) {
                part.growth = KvGrowth::PerRequest;
                part.bytes_per_entry *= u64::from(window_tokens);
            }
        }
        layout
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        Some(self.weights.clone())
    }

    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        self.host_kv.as_ref().map(|host_kv| host_kv.offload)
    }

    fn max_model_len(&self) -> u32 {
        self.rules.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.rules.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.rules.parallel.attn_dp_groups()
    }

    fn num_attn_shards(&self) -> u16 {
        self.rules.parallel.attn_shards()
    }
}
