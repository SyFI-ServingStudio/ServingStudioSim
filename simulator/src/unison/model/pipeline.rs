//! Pipeline-parallel deployments: the layers are cut into stages, each on one GPU with its own compiled program. As one model, the pipeline
//! runs all its stages in sequence in an iteration; the stage worker accounts for transfers, queueing and overlap between stages.
//!
//! Only [`PipelineBatches`] depends on the model: how an iteration's input becomes a batch (all stages use the same one).

use std::ops::Range;
use std::sync::Arc;

use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::contract::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::contract::weight_layout::WeightLayout;
use crate::timing::{CostManifest, CostNode, CostTree, FlatCostNode, LeafMetrics, SlotInput};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::CompiledProgram;

/// The deployment's batch rules.
pub trait PipelineBatches: Send + Sync + 'static {
    fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String>;
    fn logs_decode_kv_lens(&self) -> bool {
        false
    }
}

/// One stage: one GPU, TP1 / EP1.
pub struct PipelineStage<Batches> {
    batches: Arc<Batches>,
    pub layers: Range<u32>,
    /// Root label of the stage's tree. The analyzer reads the stage's place and layers from it
    /// (`analyzer/rust/src/optimality/pipeline.rs`).
    label: String,
    pub forward: CompiledProgram,
    pub kv_cache_layout: KvCacheLayout,
}

/// The whole pipeline.
pub struct Pipeline<Batches> {
    name: String,
    batches: Arc<Batches>,
    stages: Vec<Arc<PipelineStage<Batches>>>,
    /// All stages' caches together, with the bytes per token spread over all stages.
    kv_cache_layout: KvCacheLayout,
    activation_bytes_per_token: u64,
    pub weights: Option<WeightLayout>,
    tree: CostTree,
    flat_cost_nodes: Vec<FlatCostNode>,
}

/// vLLM's default `get_pp_indices`: the `[start, end)` layers of every stage. The remainder goes one layer each to the
/// stages before the last, from the second-to-last backwards. The caller checks `1 <= stage_count <= layer_count`.
pub fn pp_indices(layer_count: u32, stage_count: u16) -> Vec<(u32, u32)> {
    let stages = u32::from(stage_count);
    assert!((1..=layer_count).contains(&stages), "stage_count {stages} must be in 1..={layer_count}");
    let (share, remainder) = (layer_count / stages, layer_count % stages);
    let mut start = 0;
    (0..stages).map(|stage| {
        // The last `remainder` stages before the final one.
        let takes_extra = stage + 1 < stages && stage + 1 + remainder >= stages;
        let end = start + share + u32::from(takes_extra);
        (std::mem::replace(&mut start, end), end)
    }).collect()
}

/// Shifts the slot indices of a tree that is appended after others.
pub fn with_slot_offset(node: &CostNode, offset: usize) -> CostNode {
    let shifted = |children: &[CostNode]| children.iter().map(|child| with_slot_offset(child, offset)).collect();
    match node {
        CostNode::Leaf(slot) => CostNode::Leaf(slot + offset),
        CostNode::Sum(children) => CostNode::Sum(shifted(children)),
        CostNode::Max { overlap, children } => CostNode::Max { overlap: *overlap, children: shifted(children) },
        CostNode::Parallel { contention, children } => CostNode::Parallel { contention: contention.clone(), children: shifted(children) },
        CostNode::Scale { n, child } => CostNode::Scale { n: *n, child: Box::new(with_slot_offset(child, offset)) },
        CostNode::Labeled { label, child } => CostNode::Labeled { label: label.clone(), child: Box::new(with_slot_offset(child, offset)) },
    }
}

impl<Batches: PipelineBatches> Pipeline<Batches> {
    /// `stages` are (layer range, program, cache), in order. `activation_bytes_per_token`: bytes a token sends to the next stage.
    pub fn new(name: String, batches: Batches, stages: Vec<(Range<u32>, CompiledProgram, KvCacheLayout)>, kv_cache_layout: KvCacheLayout, activation_bytes_per_token: u64) -> Self {
        let batches = Arc::new(batches);
        let stage_count = stages.len();
        let stages: Vec<_> = stages.into_iter().enumerate()
            .map(|(index, (layers, forward, kv_cache_layout))| {
                let label = format!("{name} pipeline stage {index} of {stage_count} [layers {}..{}]", layers.start, layers.end);
                Arc::new(PipelineStage { batches: batches.clone(), layers, label, forward, kv_cache_layout })
            })
            .collect();
        let (mut slots, mut children) = (Vec::new(), Vec::new());
        for stage in &stages {
            let tree = stage.forward.tree();
            children.push(CostNode::Labeled { label: stage.label.clone(), child: Box::new(with_slot_offset(&tree.root, slots.len())) });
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

    /// The cache of the tightest stage: the one with the most bytes per token.
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stage_kv_cache_layouts().max_by_key(|layout| layout.per_token_bytes()).expect("at least one stage").clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(self.stage_kv_cache_layouts().cloned().collect())
    }

    pub fn activation_bytes_per_token(&self) -> u64 {
        self.activation_bytes_per_token
    }

    /// Evaluates the stages in order; slots (and Inputs) are concatenated in stage order.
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
        let slot_origins = self.stages.iter().flat_map(|stage| stage.forward.slot_origins()).cloned().collect();
        self.tree.manifest().with_slot_origins(slot_origins)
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
        self.forward.eval(&self.batches.iteration_batch(input).expect("the input breaks the deployment's rules"), slots, scratch)
    }
    fn eval_iter_with_inputs(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&self.batches.iteration_batch(input).expect("the input breaks the deployment's rules"), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.labeled_manifest(&self.label)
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

#[cfg(test)]
mod tests {
    use super::pp_indices;

    #[test]
    fn pp_indices_follow_vllm() {
        assert_eq!(pp_indices(78, 4), [(0, 19), (19, 39), (39, 59), (59, 78)]);
        let sizes = |layers, stages| pp_indices(layers, stages).into_iter().map(|(start, end)| end - start).collect::<Vec<_>>();
        assert_eq!(sizes(78, 8), [9, 10, 10, 10, 10, 10, 10, 9]);
        assert_eq!(sizes(11, 4), [3, 3, 3, 2]);
        assert_eq!(sizes(13, 4), [3, 3, 4, 3]);
        assert_eq!(sizes(5, 1), [5]);
        for stages in 1..=78 {
            let ranges = pp_indices(78, stages);
            assert!(ranges.windows(2).all(|pair| pair[0].1 == pair[1].0) && ranges[0].0 == 0 && ranges.last().unwrap().1 == 78);
        }
    }
}
