//! Ergo MXFP4（vLLM）：`arch/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark.rs` 和 `arch/ergo_vllm_mxfp4_pp.rs` 的 DSL 版本，建模逐项照搬
//! （各 kernel 的取舍和出处见原 arch 和它的 worklet 的文档）。
//!
//! 一份网络（[`model`]）覆盖全部部署：TP × DP attention + EP MoE，带或不带 DSpark draft（draft 见
//! [`dspark_draft`](super::dspark_draft)），流水线并行（[`pipeline`]：每个 stage 是 TP1 / EP1 的一段层）。引擎规则在 [`batch`]。
//!
//! 与原 arch 的差别：流水线每 token 的传输字节由 stage 输出端口的张量算出，残差流是 fp32，见 [`pipeline`]。

mod attention;
pub(crate) mod batch;
pub mod config;
mod ffn;
mod model;
pub mod pipeline;
#[cfg(test)]
mod launch_tests;
#[cfg(test)]
mod tests;

use std::ops::Range;

use crate::contract::{IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::unison::model::ergo::config::{ErgoModelCfg, ErgoParallel, kv_cache_layout, kv_cache_layout_nospec};
use crate::contract::kv_layout::KvCacheLayout;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{
    AllReduceFusionSpec, AllReduceSpec, CuteGemmRsSpec, ElementwiseSpec, FlashinferAttnRectSpec, FusedAgGemmSpec, GemmFp32OutputSpec, KvCacheAppendSpec,
    MegaMoeRelu2PostnormSpec, MoeEpReduceScatterSpec, MoeFusedTopkSpec, PagedAttnBatchDecodeSpec, PagedAttnBatchPrefillSpec, RmsNormSpec, RowAllGatherSpec,
    SandwichGatedResidualRmsNormSpec, SiluAndMulSpec, SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, Recording};
use crate::unison::model::dspark_draft::{DsparkDraft, DsparkConfig, check_draft};
use crate::unison::op::AllReducePath;

use self::batch::BatchRules;
use self::model::{Deployment, Ergo};

/// 部署：每个 kernel 的候选 backend，取自 `parallel.backends`。`samples`：录的这段层后面有采样（流水线只有最后一个 stage 有）。
fn backend_defaults(parallel: &ErgoParallel, samples: bool) -> BackendDefaults {
    let backends = &parallel.backends;
    let mut defaults = BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &backends.bf16_gemm)
        .kind_with_dtype::<SingleGemmSpec>(DType::Mxfp8E4m3, &backends.mxfp8_gemm)
        .kind::<GemmFp32OutputSpec>(&backends.router_gemm)
        .kind::<ElementwiseSpec>(&backends.elementwise)
        .kind::<RmsNormSpec>(&backends.rms_norm)
        .kind::<SandwichGatedResidualRmsNormSpec>(&backends.sandwich_norm)
        .kind::<SiluAndMulSpec>(&backends.act)
        .kind::<RowAllGatherSpec>(&backends.sp_collective)
        .kind::<MoeEpReduceScatterSpec>(&backends.sp_collective)
        .kind::<FusedAgGemmSpec>(&backends.fused_ag_gemm)
        .kind::<CuteGemmRsSpec>(&backends.cute_gemm_rs)
        .kind::<KvCacheAppendSpec>(&backends.kv_append)
        .kind::<PagedAttnBatchDecodeSpec>(&backends.trtllm_attn)
        .kind::<PagedAttnBatchPrefillSpec>(&backends.trtllm_attn)
        .kind::<MoeFusedTopkSpec>(&backends.topk)
        .kind::<MegaMoeRelu2PostnormSpec>(&backends.mega_moe)
        .kind::<FlashinferAttnRectSpec>(&backends.draft_attn)
        .kind::<AllReduceSpec>(&backends.draft_ar_large);
    if !backends.draft_ar_fusion.is_empty() {
        defaults = defaults.kind::<AllReduceFusionSpec>(&backends.draft_ar_fusion);
    }
    if samples {
        defaults = defaults.call("batch_sharded_sample", &["torch_vllm"]);
    }
    defaults
}

/// 编译好的 Ergo（整个网络，或流水线的一个 stage）。不带 draft 时走 [`IterwiseUnifiedModel`]，带 draft 走 [`SpeculativeUnifiedModel`]。
pub struct UnisonErgoModel {
    pub name: String,
    rules: BatchRules,
    kv_cache_layout: KvCacheLayout,
    forward: CompiledProgram,
}

/// `draft` 为 None 时不投机，要求 `parallel.draft_tokens == 0`。
#[allow(clippy::too_many_arguments)]
pub fn build(name: String, model: &ErgoModelCfg, draft: Option<&DsparkConfig>, parallel: ErgoParallel, demand: &ExpertDemand, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonErgoModel, BuildError> {
    check_deployment(model, draft, &parallel).map_err(|reason| BuildError::InvalidProgram { program: name.clone(), reason })?;
    let recording = record_layers(model, draft, &parallel, demand, 0..model.num_hidden_layers);
    let forward = CompiledProgram::build(&recording, "forward", &name, folding, &backend_defaults(&parallel, true), bridge)?;
    let kv_cache_layout = match draft {
        Some(draft) => kv_cache_layout(model, draft, parallel.tp_size),
        None => kv_cache_layout_nospec(model, parallel.tp_size),
    };
    let rules = BatchRules { parallel, draft_window: draft.map_or(0, |draft| draft.sliding_window) };
    Ok(UnisonErgoModel { name, rules, kv_cache_layout, forward })
}

/// 录制网络的一段层：第 0 层前面的 embedding、最后一层后面的采样和 draft 跟着它们的层走。
fn record_layers(model: &ErgoModelCfg, draft: Option<&DsparkConfig>, parallel: &ErgoParallel, demand: &ExpertDemand, layers: Range<u32>) -> Recording {
    let deployment = Deployment::new(model, parallel);
    dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(crate::unison::model::dspark_draft::PROVIDED_ROW_COUNTS);
        let draft = draft.map(|config| {
            // 没有融合 all-reduce 的 backend：全走 NCCL。
            let path = if parallel.backends.draft_ar_fusion.is_empty() { AllReducePath::Nccl } else { AllReducePath::FusionThenNccl { max_rows: parallel.max_step_rows() } };
            (DsparkDraft::new(config, parallel.draft_tokens, deployment.group(), path), config.num_aux_layers)
        });
        Ergo::new(deployment.clone(), demand, layers, draft).forward();
    })
}

/// 拒绝的部署与原 arch 的 `build` / `build_nospec` 相同。
fn check_deployment(model: &ErgoModelCfg, draft: Option<&DsparkConfig>, parallel: &ErgoParallel) -> Result<(), String> {
    let (tp, dp) = (u32::from(parallel.tp_size), u32::from(parallel.dp_size));
    if tp == 0 || dp == 0 {
        return Err(format!("tp_size ({tp}) and dp_size ({dp}) must be >= 1"));
    }
    let widths = [
        ("num_attention_heads", model.num_attention_heads),
        ("num_key_value_heads", model.num_key_value_heads),
        ("vocab_size", model.vocab_size),
        ("first_dense_intermediate_size", model.first_dense_intermediate_size),
    ];
    for (what, width) in widths {
        if width % tp != 0 {
            return Err(format!("{what} {width} must divide by TP {tp}"));
        }
    }
    if model.num_experts % (tp * dp) != 0 {
        return Err(format!("num_experts {} must divide by EP {} (tp={tp}, dp={dp})", model.num_experts, tp * dp));
    }
    match draft {
        Some(draft) => check_draft(draft, parallel.draft_tokens, tp),
        None if parallel.draft_tokens != 0 => Err(format!("non-speculative Ergo requires draft_tokens == 0, got {}", parallel.draft_tokens)),
        None => Ok(()),
    }
}

impl UnisonErgoModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    fn iterwise_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        if self.rules.parallel.draft_tokens != 0 {
            return Err("the non-speculative face runs a model built without a draft".into());
        }
        self.rules.iterwise(input)
    }
}

impl IterwiseUnifiedModel for UnisonErgoModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.iterwise_batch(batch).map(|_| ())
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.iterwise_batch(batch).expect("invalid Ergo input"), slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.iterwise_batch(batch).expect("invalid Ergo input"), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.rules.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.rules.parallel.dp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.rules.parallel.tp_size
    }
}

impl SpeculativeUnifiedModel for UnisonErgoModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.rules.speculative(batch).map(|_| ())
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.rules.speculative(batch).expect("invalid Ergo input"), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.rules.speculative(batch).expect("invalid Ergo input"), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.rules.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.rules.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.rules.parallel.dp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.rules.parallel.tp_size
    }

    fn drafting_slots_per_request(&self) -> u32 {
        0
    }
}
