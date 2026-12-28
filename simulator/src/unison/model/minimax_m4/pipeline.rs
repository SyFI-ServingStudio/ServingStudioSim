//! Pipeline-parallel prefill: the layers are split in order into pp even stages, each recorded as one program on dp GPUs (DP attention +
//! EP MoE, the same network as the DP deployment). The stage worker prices queueing, overlap and the transfers between stages.

use std::sync::Arc;

use super::*;
use crate::contract::kv_layout::PipelineKvShares;

/// One stage, or as [`Pipeline::whole`] all the layers, run in order in one iteration.
pub struct PipelineModel {
    model: UnisonMinimaxM4Model,
    stage_count: u16,
    hidden_size: u32,
    /// Only for the whole pipeline.
    weights: Option<WeightLayout>,
    /// Label of the tree's root. The analyzer reads the stage and layer range from it (`analyzer/rust/src/optimality/pipeline.rs`).
    label: Option<String>,
}

pub struct Pipeline {
    pub whole: PipelineModel,
    stages: Vec<Arc<PipelineModel>>,
    hidden_size: u32,
}

/// Splits the layers evenly in order; the first stages get the extra ones.
fn split_layers(layer_count: u32, stage_count: u32) -> Vec<Range<u32>> {
    let mut start = 0;
    (0..stage_count)
        .map(|stage| {
            let end = start + layer_count / stage_count + u32::from(stage < layer_count % stage_count);
            std::mem::replace(&mut start, end)..end
        })
        .collect()
}

/// After each layer, the FFN output and the residual before it go to the next add + norm; the first two local indexers also need x'_(j-1)
/// and x'_j (report eq. 6), and the latter is the residual.
fn activation_bytes_per_token(hidden_size: u32) -> u64 {
    3 * 2 * u64::from(hidden_size)
}

impl Pipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn build(name: String, model: &MinimaxM4ModelCfg, draft_config: &DsparkConfig, parallel: MinimaxM4Parallel, demand: &ExpertDemand, stage_count: u16,
        folding: LayerFolding, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let invalid = |reason: &str| BuildError::InvalidProgram { program: name.clone(), reason: reason.to_string() };
        if stage_count == 0 || u32::from(stage_count) > model.num_hidden_layers {
            return Err(invalid("PP depth must be between 1 and the number of layers"));
        }
        if parallel.tp_size != 1 || parallel.draft_tokens != 0 {
            return Err(invalid("a MiniMax-M4 PP stage runs the target alone under DP attention (tp_size 1)"));
        }
        let whole = build(name.clone(), model, draft_config, parallel.clone(), demand, None, folding, bridge)?;
        let deployment = Deployment::new(model, &parallel, None);
        let ranges = split_layers(model.num_hidden_layers, u32::from(stage_count));
        let stages = ranges.iter().enumerate()
            .map(|(index, layers)| {
                let layer_count = layers.end - layers.start;
                let mut kv_cache_layout = whole.kv_cache_layout.clone();
                for part in &mut kv_cache_layout.parts {
                    part.bytes_per_entry = part.bytes_per_entry / u64::from(model.num_hidden_layers) * u64::from(layer_count);
                }
                let stage_name = format!("{name}.stage{index}");
                let forward = compile_layers(&stage_name, &deployment, draft_config, demand, layers.clone(), &kv_cache_layout, folding, bridge)?;
                let dense = layers.end.min(model.num_dense_layers()).saturating_sub(layers.start);
                let label = format!("minimax_m4 pipeline stage {index} of {stage_count} (MinimaxM4PpStage) [layers {}..{}: {dense} dense + {} MoE]",
                    layers.start, layers.end, layer_count - dense);
                let stage = UnisonMinimaxM4Model { name: stage_name, rules: whole.rules.clone(), kv_cache_layout, host_kv: None, weights: whole.weights.clone(), forward };
                Ok(Arc::new(PipelineModel { model: stage, stage_count: 1, hidden_size: model.hidden_size, weights: None, label: Some(label) }))
            })
            .collect::<Result<Vec<_>, BuildError>>()?;
        let layer_stages = ranges.iter().enumerate().flat_map(|(index, layers)| layers.clone().map(move |_| index as u32)).collect();
        let redundant = parallel.expert_placement.num_slots(model.n_routed_experts as usize) as u32 - model.n_routed_experts;
        let weights = model.weight_layout(&MinimaxM4WeightPlacement::pipeline(layer_stages, u32::from(parallel.dp_size)).redundant(redundant));
        Ok(Pipeline { whole: PipelineModel { model: whole, stage_count, hidden_size: model.hidden_size, weights: Some(weights), label: None }, stages, hidden_size: model.hidden_size })
    }

    pub fn pp_size(&self) -> u16 {
        self.stages.len() as u16
    }

    pub fn stages(&self) -> &[Arc<PipelineModel>] {
        &self.stages
    }

    pub fn stage_kv_cache_layouts(&self) -> impl Iterator<Item = &KvCacheLayout> {
        self.stages.iter().map(|stage| &stage.model.kv_cache_layout)
    }

    /// The cache of the tightest stage: stage 0, since the first stages get the extra layers.
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stages[0].model.kv_cache_layout.clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(self.stage_kv_cache_layouts().cloned().collect())
    }

    pub fn activation_bytes_per_token(&self) -> u64 {
        activation_bytes_per_token(self.hidden_size)
    }
}

impl PipelineModel {
    /// One prefill group per attention rank, each within the token budget.
    fn batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        let parallel = &self.model.rules.parallel;
        for group in &input.groups {
            if group.decode_tokens != 0 || !group.decode_kv_lens.is_empty() || group.batch_tokens != group.prefill_tokens {
                return Err("MiniMax-M4 PP accepts prefill rows only".into());
            }
            if group.batch_tokens > parallel.max_batch_tokens {
                return Err("PP rank microbatch exceeds the architecture token budget".into());
            }
        }
        self.model.iterwise_batch(input)
    }
}

impl IterwiseUnifiedModel for PipelineModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.batch(batch).map(|_| ())
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.model.forward.eval(&self.batch(batch).expect("invalid PP prefill input"), slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.model.forward.eval_with_inputs(&self.batch(batch).expect("invalid PP prefill input"), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        match &self.label {
            Some(label) => self.model.forward.labeled_manifest(label),
            None => self.model.forward.manifest(),
        }
    }

    fn logs_decode_kv_lens(&self) -> bool {
        true
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.model.kv_cache_layout.clone()
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weights.clone()
    }

    /// Each rank sends its rows to the same rank of the next stage, all links at once; the rank with the most rows sets the time.
    fn pipeline_send_bytes(&self, batch: &UnifiedArchInput) -> Option<u64> {
        let batch = self.batch(batch).ok()?;
        let rows = batch.rank_batches.iter().map(|group| group.padded_token_count).max()?;
        Some(u64::from(rows) * batch.rank_batches.len() as u64 * activation_bytes_per_token(self.hidden_size))
    }

    fn gpus_per_replica(&self) -> u16 {
        self.stage_count * self.model.rules.parallel.dp_size
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.model.rules.parallel.dp_size
    }

    fn num_attn_shards(&self) -> u16 {
        1
    }
}
