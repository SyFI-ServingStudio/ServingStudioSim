//! 流水线并行的部署：层切成几段，每段一个 stage、一张卡，各编一个程序；整条流水线作为一个模型时，一次迭代依次跑完全部 stage。
//! stage 之间的传输、排队和重叠由 stage worker 计。
//!
//! 和模型有关的只有 [`PipelineBatches`]：怎么把一次迭代的输入变成批次（每个 stage 用同一份）。

use std::ops::Range;
use std::sync::Arc;

use crate::arch::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::arch::weight_layout::WeightLayout;
use crate::timing::{CostManifest, CostNode, CostTree, FlatCostNode, LeafMetrics, SlotInput};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::CompiledProgram;

/// 部署的批次规则。
pub trait PipelineBatches: Send + Sync + 'static {
    fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String>;
    fn logs_decode_kv_lens(&self) -> bool {
        false
    }
}

/// 一个 stage：一张卡，TP1 / EP1。
pub struct PipelineStage<Batches> {
    batches: Arc<Batches>,
    pub layers: Range<u32>,
    pub forward: CompiledProgram,
    pub kv_cache_layout: KvCacheLayout,
}

/// 整条流水线。
pub struct Pipeline<Batches> {
    name: String,
    batches: Arc<Batches>,
    stages: Vec<Arc<PipelineStage<Batches>>>,
    /// 各 stage 的 cache 合起来，每 token 的字节摊在全部 stage 上。
    kv_cache_layout: KvCacheLayout,
    activation_bytes_per_token: u64,
    pub weights: Option<WeightLayout>,
    tree: CostTree,
    flat_cost_nodes: Vec<FlatCostNode>,
}

/// 拼接几棵树时，第二棵起的 slot 编号往后移。
pub fn with_slot_offset(node: &CostNode, offset: usize) -> CostNode {
    let shifted = |children: &[CostNode]| children.iter().map(|child| with_slot_offset(child, offset)).collect();
    match node {
        CostNode::Leaf(slot) => CostNode::Leaf(slot + offset),
        CostNode::Sum(children) => CostNode::Sum(shifted(children)),
        CostNode::Max { overlap, children } => CostNode::Max { overlap: *overlap, children: shifted(children) },
        CostNode::Parallel { overlap, children } => CostNode::Parallel { overlap: *overlap, children: shifted(children) },
        CostNode::Scale { n, child } => CostNode::Scale { n: *n, child: Box::new(with_slot_offset(child, offset)) },
        CostNode::Labeled { label, child } => CostNode::Labeled { label: label.clone(), child: Box::new(with_slot_offset(child, offset)) },
    }
}

impl<Batches: PipelineBatches> Pipeline<Batches> {
    /// stages 是每段的 (层的范围, 程序, 这一段的 cache)，按顺序。activation_bytes_per_token 是一个 token 送给下一段多少字节。
    pub fn new(name: String, batches: Batches, stages: Vec<(Range<u32>, CompiledProgram, KvCacheLayout)>, kv_cache_layout: KvCacheLayout, activation_bytes_per_token: u64) -> Self {
        let batches = Arc::new(batches);
        let stages: Vec<_> = stages.into_iter()
            .map(|(layers, forward, kv_cache_layout)| Arc::new(PipelineStage { batches: batches.clone(), layers, forward, kv_cache_layout }))
            .collect();
        let (mut slots, mut children) = (Vec::new(), Vec::new());
        for (index, stage) in stages.iter().enumerate() {
            let tree = stage.forward.tree();
            let label = format!("{name} pipeline stage {index} of {} [layers {}..{}]", stages.len(), stage.layers.start, stage.layers.end);
            children.push(CostNode::Labeled { label, child: Box::new(with_slot_offset(&tree.root, slots.len())) });
            slots.extend(tree.slots.iter().cloned());
        }
        let label = format!("{name} [PP{}; stages in sequence, no transfer]", stages.len());
        let tree = CostTree { root: CostNode::Labeled { label, child: Box::new(CostNode::Sum(children)) }, slots };
        Pipeline { name, batches, stages, kv_cache_layout, activation_bytes_per_token, weights: None, flat_cost_nodes: tree.flatten(), tree }
    }

    pub fn stages(&self) -> &[Arc<PipelineStage<Batches>>] {
        &self.stages
    }

    pub fn pp_size(&self) -> u16 {
        self.stages.len() as u16
    }

    pub fn cost_tree(&self) -> &CostTree {
        &self.tree
    }

    pub fn stage_kv_cache_layouts(&self) -> impl Iterator<Item = &KvCacheLayout> {
        self.stages.iter().map(|stage| &stage.kv_cache_layout)
    }

    /// 最紧的 stage 的 cache：每 token 字节最多的那个。
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stage_kv_cache_layouts().max_by_key(|layout| layout.per_token_bytes()).expect("至少一个 stage").clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(self.stage_kv_cache_layouts().cloned().collect())
    }

    pub fn activation_bytes_per_token(&self) -> u64 {
        self.activation_bytes_per_token
    }

    /// 依次求每个 stage，slot（和 Input）按 stage 的顺序接起来。
    fn eval_stages(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, mut inputs: Option<&mut Vec<SlotInput>>) -> LeafMetrics {
        let batch = self.batches.iteration_batch(input).unwrap_or_else(|reason| panic!("{}: {reason}", self.name));
        let (mut stage_slots, mut stage_inputs) = (Vec::new(), Vec::new());
        slots.clear();
        for stage in &self.stages {
            match inputs.as_deref_mut() {
                Some(inputs) => {
                    stage_inputs.clear();
                    stage.forward.eval_with_inputs(&batch, &mut stage_slots, scratch, &mut stage_inputs);
                    inputs.append(&mut stage_inputs);
                }
                None => {
                    stage.forward.eval(&batch, &mut stage_slots, scratch);
                }
            }
            slots.extend_from_slice(&stage_slots);
        }
        CostTree::aggregate(&self.flat_cost_nodes, slots, scratch)
    }
}

impl<Batches: PipelineBatches> IterwiseUnifiedModel for Pipeline<Batches> {
    fn check_input(&self, input: &UnifiedArchInput) -> Result<(), String> {
        self.batches.iteration_batch(input).map(drop)
    }
    fn eval_iter(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.eval_stages(input, slots, scratch, None)
    }
    fn eval_iter_with_inputs(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.eval_stages(input, slots, scratch, Some(inputs))
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.tree.manifest()
    }
    fn logs_decode_kv_lens(&self) -> bool {
        self.batches.logs_decode_kv_lens()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weights.clone()
    }
    fn gpus_per_replica(&self) -> u16 {
        self.pp_size()
    }
    fn num_attn_dp_groups(&self) -> u16 {
        1
    }
    fn num_attn_shards(&self) -> u16 {
        self.pp_size()
    }
}

impl<Batches: PipelineBatches> IterwiseUnifiedModel for PipelineStage<Batches> {
    fn check_input(&self, input: &UnifiedArchInput) -> Result<(), String> {
        self.batches.iteration_batch(input).map(drop)
    }
    fn eval_iter(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.batches.iteration_batch(input).expect("输入不合部署的规则"), slots, scratch)
    }
    fn eval_iter_with_inputs(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&self.batches.iteration_batch(input).expect("输入不合部署的规则"), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn logs_decode_kv_lens(&self) -> bool {
        self.batches.logs_decode_kv_lens()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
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
