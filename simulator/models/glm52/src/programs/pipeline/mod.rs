//! Pipeline parallelism for GLM-5.2 NVFP4. Each stage is a range of layers at TP1 / EP1 and records the same network as
//! [`crate::programs::tensor_parallel`]; on one GPU there is no collective. Only the first stage has the embedding, only the last the output head.

#[cfg(test)]
mod program_tests;
#[cfg(test)]
mod tests;

use engine::contract::UnifiedArchInput;
use crate::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::kv_layout::mla_dsa_kv_cache_layout;
use crate::vllm_rules::{Glm52VllmNvfp4DsaMoeParallel, kv_cache_layout, normalize_input};
use engine::contract::kv_layout::ModelRole;
use engine::timing::bridge::DType;
use engine::timing::expert_demand::ExpertDemand;
use engine::timing::{BuildError, PerfApiBridge};
use engine::unison::batch::IterationBatch;
use engine::unison::compile::{CompiledProgram, LayerFolding};
use engine::unison::dsl;
use engine::model::pipeline::{pp_indices, Pipeline, PipelineBatches};

use crate::batch::group_batch;
use crate::programs::tensor_parallel::{attention_path, single_gpu_backends, Target};

pub struct Batches {
    max_model_len: u32,
}

impl PipelineBatches for Batches {
    fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        let group = normalize_input(input, 1, self.max_model_len)?.groups.swap_remove(0);
        if group.batch_tokens == 0 { Err("an iteration needs at least one token".to_string()) } else { Ok(group_batch(&group, 1)) }
    }
}

/// demand is that of the 75 sparse body layers, one row per request; one GPU holds all the experts.
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4PpParallel, demand: &ExpertDemand, folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<Pipeline<Batches>, BuildError> {
    let invalid = |reason: String| Err(BuildError::InvalidProgram { program: name.clone(), reason });
    if parallel.pp_size < 2 || u32::from(parallel.pp_size) > model.num_layers {
        return invalid(format!("pp_size {} must be in 2..={}", parallel.pp_size, model.num_layers));
    }
    if parallel.max_model_len == 0 || parallel.max_model_len > model.max_context.get() {
        return invalid(format!("max_model_len {} is outside the checkpoint's range", parallel.max_model_len));
    }
    let single_gpu = Glm52VllmNvfp4DsaMoeParallel { ep_size: 1, nvl_num_gpu: 1, max_model_len: parallel.max_model_len, gpu_name: parallel.gpu_name.clone() };
    let stages = pp_indices(model.num_layers, parallel.pp_size).into_iter().enumerate().map(|(index, (start, end))| {
        let recording = dsl::record(&parallel.gpu_name, || {
            dsl::provide_row_counts(crate::batch::PROVIDED_ROW_COUNTS);
            Target::new(model, 1, demand, &attention_path(&single_gpu, 1)).stage(start as usize..end as usize);
        });
        let has_moe = (start..end).any(|layer| model.mlp_layer_types[layer as usize] != "dense");
        let forward = CompiledProgram::build(&recording, "stage", &format!("{name}.stage{index}"), folding, &single_gpu_backends(has_moe), bridge)?;
        let index_layers = (start..end).filter(|layer| model.full_index_layers.contains(layer)).count() as u32;
        Ok((start..end, forward, mla_dsa_kv_cache_layout(end - start, index_layers, 1, ModelRole::Target, ModelRole::Target)))
    }).collect::<Result<Vec<_>, BuildError>>()?;
    let whole_layout = kv_cache_layout(1, Glm52MtpMode::Off).sharded(u32::from(parallel.pp_size));
    // A stage sends the residual stream and the sublayer output not yet added to it, both bf16. The indices for a next stage that shares
    // this one's top-k are not priced.
    let activation_bytes = 2 * u64::from(model.hidden_dim.get()) * u64::from(DType::Bf16.size_bytes());
    Ok(Pipeline::new(name, Batches { max_model_len: parallel.max_model_len }, stages, whole_layout, activation_bytes))
}

#[derive(Clone, Debug)]
pub struct Glm52VllmNvfp4PpParallel {
    /// Pipeline stages, one GPU each.
    pub pp_size: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
}
