//! GLM-5.3-Flash 的流水线并行：`arch/glm53_flash_vllm_fp8_pp_kda_dsa_moe.rs` 的 DSL 版本。每个 stage 是 TP1 / EP1 的一段层，录的是
//! [`super::model`] 的同一份网络；一张卡，没有集合通信。
//!
//! 边界两侧的 mHC：上一段做完 post 再把残差流送出去，下一段只做 pre，但两者按融合的 post + pre 一次发射算在下一段（同原 arch），所以
//! 程序的输入端口仍有上一个子层的输出和混合系数，送的字节只算残差流。

use crate::arch::contract::UnifiedArchInput;
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{hybrid_block_tokens, hybrid_kv_cache_layout, normalize_input};
use crate::arch::glm53_flash_vllm_fp8_pp_kda_dsa_moe::{kda_group_count, stage_ranges, Glm53FlashVllmFp8PpParallel, StageLayerCounts};
use crate::arch::glm53_flash_weights::Glm53FlashWeightPlacement;
use crate::arch::{Glm53FlashModelCfg, Glm53FlashVllmParallel};
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::{BuildError, PerfApiBridge};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl;
use crate::unison::model::pipeline::{Pipeline, PipelineBatches};

use super::dsa::DsaKernelPath;
use super::model::{backend_defaults_for, with_strided_copy_backends, graph_batch, Glm53Flash, KernelPaths};

pub struct Batches {
    max_model_len: u32,
    cudagraph_capture_sizes: Vec<u32>,
}

impl PipelineBatches for Batches {
    fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        normalize_input(input, self.max_model_len, &self.cudagraph_capture_sizes)?;
        Ok(graph_batch(input, &self.cudagraph_capture_sizes))
    }
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }
}

pub fn build(name: String, model: &Glm53FlashModelCfg, parallel: &Glm53FlashVllmFp8PpParallel, demand: &ExpertDemand, constants: &ConfigConstants, folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<Pipeline<Batches>, BuildError> {
    if parallel.max_model_len == 0 {
        return Err(BuildError::InvalidProgram { program: name, reason: "max_model_len 应大于 0".to_string() });
    }
    let ranges = stage_ranges(model.num_layers, parallel)?;
    let kda_groups = kda_group_count(model, &ranges)?;
    let single_gpu = Glm53FlashVllmParallel {
        tp_size: 1,
        enable_expert_parallel: true,
        max_model_len: parallel.max_model_len,
        gpu_name: parallel.gpu_name.clone(),
        cudagraph_capture_sizes: parallel.cudagraph_capture_sizes.clone(),
        kernel_path: parallel.kernel_path.clone(),
    };
    let mut kda_state = None;
    let mut programs = Vec::new();
    for (index, &(start, end)) in ranges.iter().enumerate() {
        let recording = dsl::record(&parallel.gpu_name, || {
            let network = Glm53Flash::new(model, &single_gpu, demand, constants, KernelPaths::default());
            kda_state = Some(network.kda_state());
            network.stage(start as usize..end as usize);
        });
        let has_dsa = (start..end).any(|layer| !model.is_kda(layer));
        programs.push(CompiledProgram::build(&recording, "stage", &format!("{name}.stage{index}"), folding, &with_strided_copy_backends(backend_defaults_for(model.quant, has_dsa.then_some(&DsaKernelPath::default())), &recording), bridge)?);
    }
    let (state_bytes, state_precision) = kda_state.expect("至少一个 stage");
    let block_tokens = hybrid_block_tokens(state_bytes, u64::from(model.kv_lora_rank));
    // 一个 KDA cache 组里各 stage 的层数不同，组数取最紧的 stage 要的。
    let layout = |dsa_layers: u32, kda_layers: u32| hybrid_kv_cache_layout(model, state_bytes, state_precision.clone(), dsa_layers, kda_layers, kda_groups, 1, block_tokens, 1);
    let stages = ranges.iter().zip(programs).map(|(&(start, end), forward)| {
        let counts = StageLayerCounts::of(model, (start, end));
        (start..end, forward, layout(counts.dsa, counts.kda))
    }).collect();
    let whole_layout = layout(model.num_dsa_layers(), model.kda_layers.len() as u32).sharded(u32::from(parallel.pp_size));
    let activation_bytes = u64::from(model.hc_mult) * u64::from(model.hidden) * u64::from(DType::Bf16.size_bytes());
    let mut cudagraph_capture_sizes = parallel.cudagraph_capture_sizes.clone();
    cudagraph_capture_sizes.sort_unstable();
    cudagraph_capture_sizes.dedup();
    let mut pipeline = Pipeline::new(name, Batches { max_model_len: parallel.max_model_len, cudagraph_capture_sizes }, stages, whole_layout, activation_bytes);
    let layer_stages = ranges.iter().enumerate().flat_map(|(stage, &(start, end))| (start..end).map(move |_| stage as u32)).collect();
    pipeline.weights = Some(model.weight_layout(&Glm53FlashWeightPlacement::pipeline(layer_stages)));
    Ok(pipeline)
}
