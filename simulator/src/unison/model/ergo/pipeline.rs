//! 流水线并行：层按 vLLM 的规则切成 pp 段，每段一个 stage，一张卡（TP1 / EP1），录的是同一份网络的一段。排队、重叠和 stage 之间的
//! 传输由 stage worker 计。
//!
//! stage 之间每 token 送多少字节由 stage 程序的输出端口算出：fp32 的残差流和 bf16 的下一层输入，6·hidden 字节。原 arch 手写的是
//! 4·hidden（两者都当 bf16）。残差流是 fp32 见 L1 `sandwich_gated_residual_rms_norm` 的 `residual_dtype`。

use std::sync::Arc;

use super::*;
use crate::arch::ergo_vllm_mxfp4_pp::{stage_kv_cache_layout, ErgoPpParallel, ErgoStageLayerCounts};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::{DEFAULT_FUSED_AG_MIN_ROWS, DEFAULT_FUSED_RS_MIN_ROWS};
use crate::arch::kv_layout::PipelineKvShares;
use crate::common::Fabric;
use crate::timing::{CostNode, CostTree, FlatCostNode};
use crate::unison::model::pipeline::{pp_indices, with_slot_offset};

/// 一个 stage。
pub struct PipelineStage {
    model: UnisonErgoModel,
    /// 树根的标签：stage 编号和层的范围。
    label: String,
}

/// 整条流水线。作为 [`IterwiseUnifiedModel`]，一次迭代依次跑完全部 stage，不含传输。
pub struct Pipeline {
    stages: Vec<Arc<PipelineStage>>,
    sent_bytes_per_token: u64,
    tree: CostTree,
    flat_cost_nodes: Vec<FlatCostNode>,
}

/// 程序的全部输出端口每行多少字节（各张量第一维之外的元素数 × dtype）。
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

    /// 最紧的 stage 的 cache：每 token 字节最多的那个。
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stage_kv_cache_layouts().max_by_key(|layout| layout.per_token_bytes()).expect("a pipeline has stages").clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(self.stage_kv_cache_layouts().cloned().collect())
    }

    /// stage 送给下一个 stage 的每 token 字节数，由输出端口的张量算出；只有一个 stage 时没有传输，是 0。
    pub fn activation_bytes_per_token(&self) -> u64 {
        self.sent_bytes_per_token
    }

    /// 依次求每个 stage，slot（和 Input）按 stage 的顺序接起来。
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
