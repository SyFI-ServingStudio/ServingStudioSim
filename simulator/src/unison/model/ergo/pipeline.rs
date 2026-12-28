//! Pipeline parallelism: layers are split into pp runs by vLLM's rule, each a stage on one GPU (TP1 / EP1) that records its part of the
//! same network. The stage worker counts queueing, overlap and transfers between stages.
//!
//! Bytes sent per token come from the stage program's output ports: the fp32 residual stream and the bf16 input of the next layer,
//! 6·hidden bytes. For the fp32 residual see `residual_dtype` of the L1 kernel `sandwich_gated_residual_rms_norm`.

use std::sync::Arc;

use super::*;
use crate::unison::model::ergo::config::{DEFAULT_FUSED_AG_MIN_ROWS, DEFAULT_FUSED_RS_MIN_ROWS};
use crate::contract::kv_layout::PipelineKvShares;
use crate::common::Fabric;
use crate::timing::{CostNode, CostTree, FlatCostNode};
use crate::unison::model::pipeline::{pp_indices, with_slot_offset};
use crate::unison::model::ergo::config::{ErgoBackends, ErgoModelCfg, KV_BLOCK_TOKENS, POOL0_NULL_BLOCK_BYTES_PER_GPU};
use crate::contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision};

/// One stage.
pub struct PipelineStage {
    model: UnisonErgoModel,
    /// The label of the tree's root: stage index and layer range.
    label: String,
}

/// The whole pipeline. As an [`IterwiseUnifiedModel`], one iteration runs all stages in sequence, transfers excluded.
pub struct Pipeline {
    stages: Vec<Arc<PipelineStage>>,
    sent_bytes_per_token: u64,
    tree: CostTree,
    flat_cost_nodes: Vec<FlatCostNode>,
}

/// Bytes per row of all the program's output ports (elements past the first dimension × dtype, over the tensors).
fn output_bytes_per_row(recording: &Recording) -> u64 {
    recording.programs[recording.program_index("forward")].output_ports.iter()
        .flat_map(|(_, tensors)| tensors)
        .map(|&tensor| {
            let info = recording.tensor_info(tensor);
            info.shape[1..].iter().map(|extent| u64::from(extent.fixed().get())).product::<u64>() * u64::from(info.dtype.size_bytes())
        })
        .sum()
}

impl Pipeline {
    pub fn build(name: String, model: &ErgoModelCfg, pipeline: ErgoPpParallel, demand: &ExpertDemand, folding: LayerFolding, bridge: &PerfApiBridge)
        -> Result<Self, BuildError> {
        let stage_count = pipeline.pp_size;
        if stage_count == 0 || u32::from(stage_count) > model.num_hidden_layers {
            return Err(BuildError::InvalidProgram { program: name, reason: format!("pp_size {stage_count} must be in 1..={}", model.num_hidden_layers) });
        }
        let parallel = ErgoParallel {
            tp_size: 1,
            dp_size: 1,
            gpu_name: pipeline.gpu_name,
            ep_fabric: Fabric::Nvlink,
            max_model_len: pipeline.max_model_len,
            max_batch_tokens: pipeline.max_batch_tokens,
            cudagraph_capture_sizes: pipeline.cudagraph_capture_sizes,
            draft_tokens: 0,
            fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
            fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
            backends: pipeline.backends,
        };
        let mut sent_bytes_per_token = 0;
        let mut stages = Vec::new();
        for (index, (start, end)) in pp_indices(model.num_hidden_layers, stage_count).into_iter().enumerate() {
            let recording = record_layers(model, None, &parallel, demand, start..end);
            let samples = end == model.num_hidden_layers;
            if !samples {
                let sent = output_bytes_per_row(&recording);
                assert!(sent_bytes_per_token == 0 || sent_bytes_per_token == sent, "各 stage 送的端口相同");
                sent_bytes_per_token = sent;
            }
            let stage_name = format!("{name}.stage_{index}");
            let forward = CompiledProgram::build(&recording, "forward", &stage_name, folding, &backend_defaults(&parallel, samples), bridge)?;
            stages.push(Arc::new(PipelineStage {
                label: format!("{stage_name} [layers {start}..{end}; TP1/EP1]"),
                model: UnisonErgoModel {
                    name: stage_name,
                    rules: BatchRules { parallel: parallel.clone(), draft_window: 0 },
                    kv_cache_layout: stage_kv_cache_layout(model, ErgoStageLayerCounts::of((start, end), model)),
                    forward,
                },
            }));
        }
        let (mut slots, mut children) = (Vec::new(), Vec::new());
        for stage in &stages {
            let tree = stage.cost_tree();
            children.push(with_slot_offset(&tree.root, slots.len()));
            slots.extend(tree.slots);
        }
        let label = format!("{name} [PP{stage_count}; one TP1/EP1 GPU per stage; stages in sequence, no transfer; timing_context<={}]", parallel.max_model_len);
        let tree = CostTree { root: CostNode::Labeled { label, child: Box::new(CostNode::Sum(children)) }, slots };
        Ok(Pipeline { flat_cost_nodes: tree.flatten(), stages, sent_bytes_per_token, tree })
    }

    pub fn pp_size(&self) -> u16 {
        self.stages.len() as u16
    }

    pub fn stages(&self) -> &[Arc<PipelineStage>] {
        &self.stages
    }

    pub fn stage_kv_cache_layouts(&self) -> impl Iterator<Item = &KvCacheLayout> {
        self.stages.iter().map(|stage| &stage.model.kv_cache_layout)
    }

    /// The cache of the tightest stage: the one with the most bytes per token.
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stage_kv_cache_layouts().max_by_key(|layout| layout.per_token_bytes()).expect("a pipeline has stages").clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(self.stage_kv_cache_layouts().cloned().collect())
    }

    /// Bytes per token a stage sends to the next, from its output ports' tensors; 0 with a single stage, which sends nothing.
    pub fn activation_bytes_per_token(&self) -> u64 {
        self.sent_bytes_per_token
    }

    /// Evaluates the stages in order; slots (and Inputs) are joined in stage order.
    fn eval_stages(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, mut inputs: Option<&mut Vec<SlotInput>>) -> LeafMetrics {
        let batch = self.stages[0].model.iterwise_batch(batch).expect("invalid Ergo pipeline input");
        let (mut stage_slots, mut stage_inputs) = (Vec::new(), Vec::new());
        slots.clear();
        for stage in &self.stages {
            match inputs.as_deref_mut() {
                Some(inputs) => {
                    stage.model.forward.eval_with_inputs(&batch, &mut stage_slots, scratch, &mut stage_inputs);
                    inputs.append(&mut stage_inputs);
                }
                None => {
                    stage.model.forward.eval(&batch, &mut stage_slots, scratch);
                }
            }
            slots.extend_from_slice(&stage_slots);
        }
        CostTree::aggregate(&self.flat_cost_nodes, slots, scratch)
    }
}

impl IterwiseUnifiedModel for Pipeline {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.stages[0].check_input(batch)
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.eval_stages(batch, slots, scratch, None)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.eval_stages(batch, slots, scratch, Some(inputs))
    }

    fn cost_log_manifest(&self) -> CostManifest {
        let slot_origins = self.stages.iter().flat_map(|stage| stage.model.forward.slot_origins()).cloned().collect();
        self.tree.manifest().with_slot_origins(slot_origins)
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.pipeline_kv_cache_layout()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.pp_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        1
    }
}

impl PipelineStage {
    pub fn cost_tree(&self) -> CostTree {
        let mut tree = self.model.forward.tree().clone();
        tree.root = CostNode::Labeled { label: self.label.clone(), child: Box::new(tree.root) };
        tree
    }
}

impl IterwiseUnifiedModel for PipelineStage {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        IterwiseUnifiedModel::check_input(&self.model, batch)
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.model.eval_iter(batch, slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.model.eval_iter_with_inputs(batch, slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.model.forward.labeled_manifest(&self.label)
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.model.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        1
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        1
    }
}

/// Parallelism and runtime knobs for Ergo pure-PP (`TP=1, EP=1` per stage).
#[derive(Clone, Debug)]
pub struct ErgoPpParallel {
    pub pp_size: u16,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub cudagraph_capture_sizes: Vec<u32>,
    pub backends: ErgoBackends,
}

/// Exact layer breakdown of one Ergo pipeline stage `[start, end)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErgoStageLayerCounts {
    /// SWA-512 dense layers (layer 0 when `num_dense_blocks == 1`).
    pub dense_swa: u32,
    /// Global NoPE dense layers (0 for standard Ergo).
    pub dense_global: u32,
    /// SWA-512 MoE layers.
    pub swa_moe: u32,
    /// Global NoPE MoE layers.
    pub global_moe: u32,
}

impl ErgoStageLayerCounts {
    pub fn of(layers: (u32, u32), model: &ErgoModelCfg) -> Self {
        let mut out = Self::default();
        let every = model.global_attention_every_n_layers.max(1);
        for layer in layers.0..layers.1 {
            let is_global = (layer + 1) % every == 0;
            let is_dense = layer < model.num_dense_blocks;
            match (is_dense, is_global) {
                (true, false) => out.dense_swa += 1,
                (true, true) => out.dense_global += 1,
                (false, false) => out.swa_moe += 1,
                (false, true) => out.global_moe += 1,
            }
        }
        out
    }

    pub fn swa_layers(&self) -> u32 {
        self.dense_swa + self.swa_moe
    }

    pub fn global_layers(&self) -> u32 {
        self.dense_global + self.global_moe
    }

    pub fn moe_layers(&self) -> u32 {
        self.swa_moe + self.global_moe
    }

    pub fn total_layers(&self) -> u32 {
        self.dense_swa + self.dense_global + self.swa_moe + self.global_moe
    }
}

/// Pool 0 KV cache layout for one Ergo PP stage (`TP=1`, 32-token blocks,
/// 1 Pool 0 null block = `256 KiB/GPU`).
pub fn stage_kv_cache_layout(model: &ErgoModelCfg, counts: ErgoStageLayerCounts) -> KvCacheLayout {
    let global_bpt = u64::from(counts.global_layers())
        * 2
        * u64::from(model.num_key_value_heads)
        * u64::from(model.head_dim); // FP8 = 1 B/elem
    let swa_bpt = u64::from(counts.swa_layers())
        * 2
        * u64::from(model.num_key_value_heads)
        * u64::from(model.head_dim)
        * 2; // BF16 = 2 B/elem

    let mut layout = KvCacheLayout::new();
    if global_bpt > 0 {
        layout = layout.with_part(
            KvCachePart::per_token("target_global", global_bpt, KvPrecision::FP8_E4M3).sharded(1),
        );
    }
    if swa_bpt > 0 {
        layout = layout.with_part(
            KvCachePart::sliding_window(
                "target_swa",
                model.local_attention_window,
                swa_bpt,
                KvPrecision::BF16,
            )
            .sharded(1),
        );
    }
    layout.with_engine(EngineOverhead {
        block_tokens: Some(KV_BLOCK_TOKENS),
        fixed_device_bytes: POOL0_NULL_BLOCK_BYTES_PER_GPU,
    })
}
