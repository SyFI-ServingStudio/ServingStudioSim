//! GLM-5.3-Flash 的流水线并行：`arch/glm53_flash_vllm_fp8_pp_kda_dsa_moe.rs` 的 DSL 版本。每个 stage 是 TP1 / EP1 的一段层，录的是
//! [`super::model`] 的同一份网络；一张卡，没有集合通信。
//!
//! 边界两侧的 mHC：上一段做完 post 再把残差流送出去，下一段只做 pre，但两者按融合的 post + pre 一次发射算在下一段（同原 arch），所以
//! 程序的输入端口仍有上一个子层的输出和混合系数，送的字节只算残差流。

use crate::contract::UnifiedArchInput;
use crate::unison::model::glm53_flash_config::{hybrid_block_tokens, hybrid_kv_cache_layout, normalize_input};
use crate::unison::model::glm53_flash_config::Glm53FlashWeightPlacement;
use crate::unison::model::glm53_flash_config::{Glm53FlashModelCfg, Glm53FlashVllmParallel};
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
use crate::unison::model::pipeline::pp_indices;
use crate::unison::model::glm53_flash_config;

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

pub(crate) const ARCH_KIND: &str = "glm53_flash_vllm_fp8_pp_kda_dsa_moe";

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

#[derive(Clone, Debug)]
pub struct Glm53FlashVllmFp8PpParallel {
    /// Pipeline stages, one GPU each.
    pub pp_size: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM `--cudagraph-capture-sizes`; empty runs eager (no padding).
    pub cudagraph_capture_sizes: Vec<u32>,
    /// vLLM `VLLM_PP_LAYER_PARTITION`: layers per stage, in stage order.
    /// Empty: vLLM's default `get_pp_indices` split.
    pub layer_partition: Vec<u32>,
    pub kernel_path: glm53_flash_config::Glm53FlashKernelPath,
}

/// Each stage's `[start, end)` layer range: `layer_partition` when given,
/// else vLLM's `get_pp_indices`.
pub fn stage_ranges(
    num_layers: u32,
    parallel: &Glm53FlashVllmFp8PpParallel,
) -> Result<Vec<(u32, u32)>, BuildError> {
    validate_pp_size(parallel.pp_size, num_layers)?;
    let partition = &parallel.layer_partition;
    if partition.is_empty() {
        return Ok(pp_indices(num_layers, parallel.pp_size));
    }
    if partition.len() != usize::from(parallel.pp_size)
        || partition.contains(&0)
        || partition.iter().sum::<u32>() != num_layers
    {
        return Err(fit_failed(format!(
            "layer_partition {partition:?} must give {} positive layer counts summing to {num_layers}",
            parallel.pp_size
        )));
    }
    let mut start = 0;
    Ok(partition
        .iter()
        .map(|&layers| {
            let range = (start, start + layers);
            start += layers;
            range
        })
        .collect())
}

pub(crate) fn validate_pp_size(pp_size: u16, num_layers: u32) -> Result<(), BuildError> {
    // One stage is the whole model on one GPU: stage 0 is also the last.
    if pp_size == 0 || u32::from(pp_size) > num_layers {
        return Err(fit_failed(format!(
            "pp_size {pp_size} must be in 1..={num_layers}"
        )));
    }
    Ok(())
}

/// vLLM's `_pp_balanced_mamba_group_count`: the KDA cache-group count `G`. Each
/// KDA group stores one layer per stage inside one of that stage's DSA tensors,
/// so every stage needs `G >= ceil(kda / dsa)`, and a stage with KDA layers but
/// no DSA layer has nowhere to put them.
pub fn kda_group_count(
    model: &Glm53FlashModelCfg,
    stage_ranges: &[(u32, u32)],
) -> Result<u32, BuildError> {
    let pp_size = stage_ranges.len();
    let whole = StageLayerCounts::of(model, (0, model.num_layers));
    let mut groups = whole.kda.div_ceil(whole.dsa.max(1));
    for (stage, &range) in stage_ranges.iter().enumerate() {
        let counts = StageLayerCounts::of(model, range);
        if counts.kda == 0 {
            continue;
        }
        if counts.dsa == 0 {
            return Err(fit_failed(format!(
                "PP{pp_size} stage {stage} (layers {}..{}) has KDA layers but no DSA layer; \
                 vLLM's hybrid cache grouping cannot place its state",
                range.0, range.1
            )));
        }
        groups = groups.max(counts.kda.div_ceil(counts.dsa));
    }
    Ok(groups)
}

/// How many layers of each kind one stage runs, and so what it caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageLayerCounts {
    /// Kimi Delta Attention layers: per-request recurrent state.
    pub kda: u32,
    /// DeepSeek sparse-attention layers: per-token MLA latent + kpool index.
    pub dsa: u32,
    /// Dense-FFN layers (the first three).
    pub dense_ffn: u32,
}

impl StageLayerCounts {
    pub fn of(model: &Glm53FlashModelCfg, layers: (u32, u32)) -> Self {
        let mut counts = Self::default();
        for layer in layers.0..layers.1 {
            if model.kda_layers.contains(&layer) {
                counts.kda += 1;
            } else {
                counts.dsa += 1;
            }
            if layer < model.first_k_dense_replace {
                counts.dense_ffn += 1;
            }
        }
        counts
    }

    pub fn total(&self) -> u32 {
        self.kda + self.dsa
    }
}
