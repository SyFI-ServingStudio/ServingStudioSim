//! GLM-5.2 NVFP4 的流水线并行：`arch/glm52_vllm_nvfp4_pp_dsa_moe.rs` 的 DSL 版本。每个 stage 是 TP1 / EP1 的一段层，录的是
//! [`super::tensor_parallel`] 的同一份网络；一张卡，没有集合通信。embedding 只在第一段，输出头只在最后一段。

use crate::contract::UnifiedArchInput;
use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::unison::model::glm52::vllm_rules::{Glm52VllmNvfp4DsaMoeParallel, kv_cache_layout, mla_dsa_kv_cache_layout, normalize_input};
use crate::contract::kv_layout::ModelRole;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::{BuildError, PerfApiBridge};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl;
use crate::unison::model::pipeline::{pp_indices, Pipeline, PipelineBatches};

use super::batch::group_batch;
use super::tensor_parallel::{attention_path, single_gpu_backends, Target};

pub struct Batches {
    max_model_len: u32,
}

impl PipelineBatches for Batches {
    fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        let group = normalize_input(input, 1, self.max_model_len)?.groups.swap_remove(0);
        if group.batch_tokens == 0 { Err("一次迭代至少一个 token".to_string()) } else { Ok(group_batch(&group, 1)) }
    }
}

/// demand 是主体 75 个 sparse 层的，每个请求一行；一张卡放得下全部专家。
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmNvfp4PpParallel, demand: &ExpertDemand, folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<Pipeline<Batches>, BuildError> {
    let invalid = |reason: String| Err(BuildError::InvalidProgram { program: name.clone(), reason });
    if parallel.pp_size < 2 || u32::from(parallel.pp_size) > model.num_layers {
        return invalid(format!("pp_size {} 应在 2..={}", parallel.pp_size, model.num_layers));
    }
    if parallel.max_model_len == 0 || parallel.max_model_len > model.max_context.get() {
        return invalid(format!("max_model_len {} 超出 checkpoint 的范围", parallel.max_model_len));
    }
    let single_gpu = Glm52VllmNvfp4DsaMoeParallel { ep_size: 1, nvl_num_gpu: 1, max_model_len: parallel.max_model_len, gpu_name: parallel.gpu_name.clone() };
    let stages = pp_indices(model.num_layers, parallel.pp_size).into_iter().enumerate().map(|(index, (start, end))| {
        let recording = dsl::record(&parallel.gpu_name, || {
            dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
            Target::new(model, 1, demand, &attention_path(&single_gpu, 1)).stage(start as usize..end as usize);
        });
        let has_moe = (start..end).any(|layer| model.mlp_layer_types[layer as usize] != "dense");
        let forward = CompiledProgram::build(&recording, "stage", &format!("{name}.stage{index}"), folding, &single_gpu_backends(has_moe), bridge)?;
        let index_layers = (start..end).filter(|layer| model.full_index_layers.contains(layer)).count() as u32;
        Ok((start..end, forward, mla_dsa_kv_cache_layout(end - start, index_layers, 1, ModelRole::Target, ModelRole::Target)))
    }).collect::<Result<Vec<_>, BuildError>>()?;
    let whole_layout = kv_cache_layout(1, Glm52MtpMode::Off).sharded(u32::from(parallel.pp_size));
    // 送给下一段的是残差流和还没加进去的子层输出，都是 bf16。共享上一段 top-k 的 stage 还要收下标，原 arch 不计。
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
