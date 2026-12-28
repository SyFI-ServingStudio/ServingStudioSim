//! AFD: attention and FFN run on different GPUs and exchange activations both ways in every layer. The attention side is one program,
//! the FFN side five: prologue (embedding), pre_attn (norm + QKV before layer 0's attention), post_attn (a layer's o_proj, router and
//! experts, then the next layer's norm + QKV), post_attn_last (the last layer, without that next part), epilogue (final norm + lm_head).

use crate::contract::{AttnArchInput, AttnLayerwiseModel, FfnArchInput, FfnLayerwiseModel};
use crate::contract::kv_layout::KvCacheLayout;
use crate::unison::model::qwen3_moe::config::MoeModelCfg;
use crate::unison::model::qwen3_moe::config::Qwen3AttnParallel;
use crate::unison::model::qwen3_moe::config::Qwen3FfnMoeParallel;
use crate::unison::model::qwen3_moe::config::Qwen3Fp8FfnMoeParallel;
use crate::common::Fabric;
use crate::unison::op::compound::moe_p2p::{MoeNetConfig, Placement};
use crate::timing::routing::RoutingDistribution;
use crate::timing::{BuildError, CostManifestDoc, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::unison::model::gqa_blocks::{attend, GqaShape, QueryKeyValue};
use crate::unison::model::iterwise::gqa_kv_cache_layout;
use crate::unison::model::grouped_experts::ExpertKernels;
use crate::unison::model::qwen3_moe::experts::ExpertPlacement;
use crate::unison::model::qwen3_moe::iterwise::backend_defaults;
use crate::unison::model::qwen3_moe::model::{attention_shape, Deployment, Qwen3Moe};
use crate::unison::op::{CommunicationGroup, PointToPointExchange};

const COMMUNICATION_BACKENDS: &[&str] = &["nccl", "nvshmem"];

// ───────────────────────── Attention side ─────────────────────────

#[program("attn")]
fn attention_layer(shape: &GqaShape) {
    let received = |name: &str, width| dsl::input_port(name, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)], shape.activation_dtype, false);
    let qkv = QueryKeyValue { query: received("query", shape.query_width()), key: received("key", shape.kv_width()), value: received("value", shape.kv_width()) };
    dsl::output_port("attention_output", vec![attend("attn", qkv, shape)]);
}

pub struct UnisonQwen3AttnLayerwiseModel {
    pub name: String,
    attention: CompiledProgram,
    num_layers: u32,
    attn_tp_size: u16,
    kv_cache_layout: KvCacheLayout,
    /// Attention output sent to the FFN side, per token, for the whole TP group.
    attn_to_ffn_bytes_per_token: u64,
}

pub fn build_attention(model_name: String, model: &MoeModelCfg, parallel: &Qwen3AttnParallel, bridge: &PerfApiBridge) -> Result<UnisonQwen3AttnLayerwiseModel, BuildError> {
    let shape = attention_shape(model, u32::from(parallel.attn_tp_size));
    let recording = dsl::record(&parallel.gpu_name, || attention_layer(&shape));
    Ok(UnisonQwen3AttnLayerwiseModel {
        attention: CompiledProgram::build(&recording, "attn", &model_name, LayerFolding::AllIdentical, &backend_defaults(COMMUNICATION_BACKENDS), bridge)?,
        name: model_name,
        num_layers: model.num_layers,
        attn_tp_size: parallel.attn_tp_size,
        kv_cache_layout: gqa_kv_cache_layout(model.num_layers, model.num_kv_heads.get(), model.head_dim.get(), model.kv_dtype, parallel.attn_tp_size),
        attn_to_ffn_bytes_per_token: u64::from(model.num_qo_heads.get() * model.head_dim.get() * model.compute_dtype().size_bytes()),
    })
}

impl UnisonQwen3AttnLayerwiseModel {
    fn batch(&self, input: &AttnArchInput) -> IterationBatch {
        assert_eq!(input.groups.len(), 1, "{}: an attention replica has exactly one group", self.name);
        IterationBatch::from_group(&input.groups[0])
    }
}

impl AttnLayerwiseModel for UnisonQwen3AttnLayerwiseModel {
    fn num_layers(&self) -> u32 {
        self.num_layers
    }
    fn gpus_per_replica(&self) -> u16 {
        self.attn_tp_size
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    fn attn_to_ffn_bytes_per_token(&self) -> u64 {
        self.attn_to_ffn_bytes_per_token
    }
    fn attn_cost(&self, _layer_idx: usize, batch: &AttnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.attention.eval(&self.batch(batch), slots, scratch)
    }
    fn attn_cost_with_inputs(&self, _layer_idx: usize, batch: &AttnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>)
        -> LeafMetrics {
        self.attention.eval_with_inputs(&self.batch(batch), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifestDoc {
        CostManifestDoc::single("attn", self.attention.manifest())
    }
}

// ───────────────────────── FFN side ─────────────────────────

/// Shared by the five programs; all layers are the same, so only one is built.
struct FfnPrograms<'a> {
    network: Qwen3Moe<'a>,
    attention_shape: GqaShape,
}

impl FfnPrograms<'_> {
    /// A received activation holding one DP group's own rows (call it inside the group's region).
    fn received(&self, name: &str, width: crate::timing::Dim) -> Tensor {
        dsl::input_port(name, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)], self.attention_shape.activation_dtype, false)
    }

    #[program("prologue")]
    fn prologue(&self) {
        let hidden = self.network.each_dp_group(|_| self.network.embed());
        dsl::output_port("hidden", hidden);
    }

    #[program("pre_attn")]
    fn pre_attention(&self) {
        let hidden = self.network.each_dp_group(|_| self.received("hidden", self.attention_shape.hidden.clone()));
        self.normalize_and_project(&hidden);
    }

    /// The activation stays on the FFN side; only q, k and v go to the attention side.
    fn normalize_and_project(&self, hidden: &[Tensor]) {
        let qkv = self.network.each_dp_group(|group| self.network.pre_attention(&self.network.layers[0], hidden[group as usize]));
        dsl::output_port("query_key_value", qkv.iter().flat_map(|qkv| [qkv.query, qkv.key, qkv.value]).collect());
    }

    /// Returns each DP group's own rows.
    fn ffn_after_attention(&self) -> Vec<Tensor> {
        let (network, layer) = (&self.network, &self.network.layers[0]);
        let routed = network.each_dp_group(|_| {
            let attention = self.received("attention_output", self.attention_shape.query_width());
            let summed = network.project_attention_output(layer, attention);
            network.normalize_and_route("post_attn.moe_router", layer, summed)
        });
        network.combine_point_to_point(&network.run_experts(layer, &routed))
    }

    #[program("post_attn")]
    fn post_attention(&self) {
        let hidden = self.ffn_after_attention();
        self.normalize_and_project(&hidden);
    }

    #[program("post_attn_last")]
    fn post_attention_last(&self) {
        let hidden = self.ffn_after_attention();
        dsl::output_port("hidden", hidden);
    }

    /// Computes logits for every token, not only each request's last one.
    #[program("epilogue")]
    fn epilogue(&self) {
        let logits = self.network.each_dp_group(|_| {
            let hidden = self.received("hidden", self.attention_shape.hidden.clone());
            self.network.final_norm_and_lm_head(hidden, RowCountSource::Tokens)
        });
        dsl::output_port("logits", logits);
    }
}

pub struct UnisonQwen3FfnLayerwiseModel {
    pub name: String,
    prologue: CompiledProgram,
    pre_attention: CompiledProgram,
    post_attention: CompiledProgram,
    post_attention_last: CompiledProgram,
    epilogue: CompiledProgram,
    experts: ExpertPlacement,
    num_layers: u32,
    ep_size: u16,
    dp_groups: u16,
    /// q, k and v sent to the attention side, per token, for the whole TP group.
    ffn_to_attn_bytes_per_token: u64,
}

/// bf16.
pub fn build_ffn_bf16(model_name: String, model: &MoeModelCfg, parallel: &Qwen3FfnMoeParallel, routing: &RoutingDistribution, bridge: &PerfApiBridge)
    -> Result<UnisonQwen3FfnLayerwiseModel, BuildError> {
    assert!(!model.fp8, "the bf16 deployment does not take fp8 weights");
    build_ffn(model_name, model, (parallel.attn_tp_size, parallel.ep_size, parallel.nvl_num_gpu), &parallel.gpu_name, routing, bridge)
}

/// fp8.
pub fn build_ffn_fp8(model_name: String, model: &MoeModelCfg, parallel: &Qwen3Fp8FfnMoeParallel, routing: &RoutingDistribution, bridge: &PerfApiBridge)
    -> Result<UnisonQwen3FfnLayerwiseModel, BuildError> {
    assert!(model.fp8, "the fp8 deployment needs fp8 weights");
    build_ffn(model_name, model, (parallel.attn_tp_size, parallel.ep_size, parallel.nvl_num_gpu), &parallel.gpu_name, routing, bridge)
}

fn build_ffn(model_name: String, model: &MoeModelCfg, (attn_tp_size, ep_size, nvl_num_gpu): (u16, u16, u16), gpu_name: &str, routing: &RoutingDistribution, bridge: &PerfApiBridge)
    -> Result<UnisonQwen3FfnLayerwiseModel, BuildError> {
    assert!(ep_size % attn_tp_size == 0, "ep {ep_size} should be a multiple of attention tp {attn_tp_size}");
    assert_eq!(routing.num_experts(), model.num_experts.get(), "the routing distribution and the model have different expert counts");
    let expert_count = model.num_experts.get();
    // The exchange follows the routing, but the experts' load is always priced with a uniform distribution.
    let uniform_ppm = vec![RoutingDistribution::TOTAL_PPM / expert_count; expert_count as usize];
    let dp_groups = ep_size / attn_tp_size;
    let deployment = Deployment {
        attention_parallel: CommunicationGroup { rank_count: u32::from(attn_tp_size), fabric: Fabric::Nvlink },
        attention_dp_groups: u32::from(dp_groups),
        all_reduce_dtype: model.compute_dtype(),
        exchange: PointToPointExchange::new(MoeNetConfig {
            backends: Vec::new(),
            gpu_name: String::new(),
            dtype: model.compute_dtype(),
            intra_fabric: Fabric::Nvlink,
            inter_fabric: Fabric::Infiniband,
            ep_size: u32::from(ep_size),
            nvl_num_gpu: u32::from(nvl_num_gpu),
            h: model.hidden.get(),
            top_k: model.top_k,
            routing: routing.clone(),
            placement: Placement::ReplicatedHeadParallel { hp_size: u32::from(attn_tp_size) },
        }),
        experts: ExpertPlacement::new(&uniform_ppm, ep_size, model.top_k, ExpertKernels::GroupedGemm),
    };
    let recording = dsl::record(gpu_name, || {
        dsl::provide_row_counts(&[super::experts::ROUTED_ROWS]);
        let programs = FfnPrograms { network: Qwen3Moe::new(model, &deployment, 1), attention_shape: attention_shape(model, u32::from(attn_tp_size)) };
        programs.prologue();
        programs.pre_attention();
        programs.post_attention();
        programs.post_attention_last();
        programs.epilogue();
    });
    let backends = backend_defaults(COMMUNICATION_BACKENDS);
    let compile = |program: &str| CompiledProgram::build(&recording, program, &model_name, LayerFolding::AllIdentical, &backends, bridge);
    let qkv_heads = model.num_qo_heads.get() + 2 * model.num_kv_heads.get();
    Ok(UnisonQwen3FfnLayerwiseModel {
        prologue: compile("prologue")?,
        pre_attention: compile("pre_attn")?,
        post_attention: compile("post_attn")?,
        post_attention_last: compile("post_attn_last")?,
        epilogue: compile("epilogue")?,
        name: model_name,
        experts: deployment.experts,
        num_layers: model.num_layers,
        ep_size,
        dp_groups,
        ffn_to_attn_bytes_per_token: u64::from(qkv_heads * model.head_dim.get() * model.compute_dtype().size_bytes()),
    })
}

impl UnisonQwen3FfnLayerwiseModel {
    fn eval(&self, program: &CompiledProgram, input: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: Option<&mut Vec<SlotInput>>)
        -> LeafMetrics {
        assert_eq!(input.tokens_per_group.len(), usize::from(self.dp_groups), "{}: wrong number of groups", self.name);
        let groups = input.tokens_per_group.iter().map(|&token_count| IterationBatch { token_count, padded_token_count: token_count, ..Default::default() }).collect();
        let batch = self.experts.with_expert_ranks(IterationBatch::from_rank_batches(groups));
        match inputs {
            Some(inputs) => program.eval_with_inputs(&batch, slots, scratch, inputs),
            None => program.eval(&batch, slots, scratch),
        }
    }

    /// Only layer 0's norm + QKV runs on its own; every later layer's is part of the previous layer's post_attn.
    fn eval_pre_attention(&self, layer_index: usize, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: Option<&mut Vec<SlotInput>>)
        -> LeafMetrics {
        if layer_index == 0 {
            return self.eval(&self.pre_attention, batch, slots, scratch, inputs);
        }
        slots.clear();
        if let Some(inputs) = inputs {
            inputs.clear();
        }
        LeafMetrics::ZERO
    }

    fn post_attention_of(&self, layer_index: usize) -> &CompiledProgram {
        if layer_index + 1 < self.num_layers as usize { &self.post_attention } else { &self.post_attention_last }
    }
}

impl FfnLayerwiseModel for UnisonQwen3FfnLayerwiseModel {
    fn num_layers(&self) -> u32 {
        self.num_layers
    }
    fn gpus_per_replica(&self) -> u16 {
        self.ep_size
    }
    fn num_dp_groups(&self) -> u16 {
        self.dp_groups
    }
    fn ffn_to_attn_bytes_per_token(&self) -> u64 {
        self.ffn_to_attn_bytes_per_token
    }
    fn pre_attn_cost(&self, layer_idx: usize, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.eval_pre_attention(layer_idx, batch, slots, scratch, None)
    }
    fn pre_attn_cost_with_inputs(&self, layer_idx: usize, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>)
        -> LeafMetrics {
        self.eval_pre_attention(layer_idx, batch, slots, scratch, Some(inputs))
    }
    fn post_attn_cost(&self, layer_idx: usize, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.eval(self.post_attention_of(layer_idx), batch, slots, scratch, None)
    }
    fn post_attn_cost_with_inputs(&self, layer_idx: usize, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>)
        -> LeafMetrics {
        self.eval(self.post_attention_of(layer_idx), batch, slots, scratch, Some(inputs))
    }
    fn prologue_cost(&self, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.eval(&self.prologue, batch, slots, scratch, None)
    }
    fn prologue_cost_with_inputs(&self, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.eval(&self.prologue, batch, slots, scratch, Some(inputs))
    }
    fn epilogue_cost(&self, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.eval(&self.epilogue, batch, slots, scratch, None)
    }
    fn epilogue_cost_with_inputs(&self, batch: &FfnArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.eval(&self.epilogue, batch, slots, scratch, Some(inputs))
    }
    fn cost_log_manifest(&self) -> CostManifestDoc {
        let mut document = CostManifestDoc::empty();
        for (section, program) in [("prologue", &self.prologue), ("pre_attn", &self.pre_attention), ("post_attn", &self.post_attention), ("post_attn_last", &self.post_attention_last), ("epilogue", &self.epilogue)] {
            document.push(section, program.manifest());
        }
        document
    }
}
