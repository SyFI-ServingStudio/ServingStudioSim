//! Pipeline parallelism for GLM-5.3-Flash. Each stage is a range of layers at TP1 / EP1, recorded from the same network as
//! [`super::model`]; it runs on one GPU, so it has no collectives.
//!
//! mHC at a stage boundary: the earlier stage finishes the post before it sends the residual stream, and the later stage runs only the pre.
//! The two are priced in the later stage as one fused post + pre launch, so its program still has input ports for the previous sublayer's
//! output and mixing coefficients, while the bytes sent are the residual stream's alone.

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
    // The stages have different numbers of layers per KDA cache group; the group count is what the tightest stage needs.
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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::contract::kv_layout::KvCacheLayout;
    use crate::contract::{ArchGroupInput, IterwiseUnifiedModel};
    use crate::timing::routing::RoutingDistribution;

    fn model_cfg() -> Glm53FlashModelCfg {
        Glm53FlashModelCfg::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json")).unwrap()
    }

    fn parallel(pp_size: u16) -> Glm53FlashVllmFp8PpParallel {
        Glm53FlashVllmFp8PpParallel {
            pp_size,
            max_model_len: 131_072,
            gpu_name: "NVIDIA B200".to_string(),
            cudagraph_capture_sizes: Vec::new(),
            layer_partition: Vec::new(),
            kernel_path: Default::default(),
        }
    }

    fn built(pp_size: u16) -> Pipeline<Batches> {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 1);
        build("unified".into(), &model_cfg(), &parallel(pp_size), &demand, &ConfigConstants::default(), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
    }

    fn sizes(pp_size: u16) -> Vec<u32> {
        pp_indices(45, pp_size)
            .into_iter()
            .map(|(start, end)| end - start)
            .collect()
    }

    #[test]
    fn stages_follow_vllm_get_pp_indices_over_45_layers() {
        assert_eq!(sizes(4), [11, 11, 12, 11]);
        assert_eq!(sizes(8), [5, 5, 6, 6, 6, 6, 6, 5]);
        assert_eq!(sizes(9), [5; 9]);
        assert_eq!(sizes(11), [4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 4]);
        assert_eq!(sizes(15), [3; 15]);
    }

    #[test]
    fn stage_layer_kinds_follow_the_hybrid_schedule() {
        let model = model_cfg();
        let counts = |range| StageLayerCounts::of(&model, range);
        let kinds = |c: StageLayerCounts| (c.kda, c.dsa, c.dense_ffn);
        // PP4: DSA layers 3, 7 | 11, 15, 19 | 23, 27, 31 | 35, 39, 43.
        let pp4: Vec<_> = pp_indices(45, 4)
            .into_iter()
            .map(|range| kinds(counts(range)))
            .collect();
        assert_eq!(pp4, [(9, 2, 3), (8, 3, 0), (9, 3, 0), (8, 3, 0)]);
        assert_eq!(kinds(counts((0, 45))), (34, 11, 3));
        // One layer per stage: a stage is either a KDA or a DSA layer.
        assert_eq!(kinds(counts((3, 4))), (0, 1, 0));
        assert_eq!(kinds(counts((2, 3))), (1, 0, 1));
    }

    #[test]
    fn each_stage_caches_only_its_own_layers() {
        let model = built(4);
        let kda_state = 64 * 128 * 128 * 4 + 3 * 8192 * 3 * 2;
        let state_bytes = |layout: &KvCacheLayout| {
            layout
                .parts
                .iter()
                .find(|part| part.name == "kda")
                .map_or(0, |part| part.bytes_per_entry)
        };
        let block_bytes = |dsa: u64| 8_576 * dsa * 545;
        for stage in model.stages() {
            let counts = StageLayerCounts::of(&model_cfg(), (stage.layers.start, stage.layers.end));
            let layout = &stage.kv_cache_layout;
            assert_eq!(layout.per_token_bytes(), u64::from(counts.dsa) * 545);
            assert_eq!(state_bytes(layout), u64::from(counts.kda) * kda_state);
            // The null block is one block of this stage's DSA layers.
            assert_eq!(
                layout.engine.fixed_device_bytes,
                block_bytes(u64::from(counts.dsa))
            );
        }
        // The stages add up to the whole model at TP1.
        let whole = model.kv_cache_layout();
        assert_eq!(whole.per_token_bytes(), 11 * 545);
        assert_eq!(state_bytes(&whole), 34 * kda_state);
        assert_eq!(whole.engine.fixed_device_bytes, block_bytes(11));
        assert_eq!(model.activation_bytes_per_token(), 4 * 4096 * 2);
    }

    #[test]
    fn kda_groups_and_block_size_follow_vllms_hybrid_manager() {
        let model = model_cfg();
        let groups: Vec<_> = [2_u16, 3, 4, 5, 8, 9, 11]
            .into_iter()
            .map(|pp_size| kda_group_count(&model, &pp_indices(45, pp_size)).unwrap())
            .collect();
        assert_eq!(groups, [4, 4, 5, 4, 5, 4, 4]);
        let pp4 = built(4);
        let pipeline = pp4.pipeline_kv_cache_layout();
        assert_eq!(pipeline.per_token_bytes(), 3 * 545);
        // A request holds one block per KDA group plus the kpool tail.
        let block_bytes = 8_576 * 3 * 545;
        let padded = |name: &str| {
            pipeline
                .parts
                .iter()
                .find(|part| part.name == name)
                .and_then(|part| part.overhead.padded_bytes_per_entry)
        };
        assert_eq!(padded("kda"), Some(5 * block_bytes));
        assert_eq!(padded("kpool_tail"), Some(block_bytes));
        for stage in pp4.stages() {
            assert_eq!(stage.kv_cache_layout.engine.block_tokens, Some(8_576));
        }
        assert_eq!(
            built(8).pipeline_kv_cache_layout().per_token_bytes(),
            2 * 545
        );
    }

    #[test]
    fn layer_partition_overrides_the_default_split() {
        let mut balanced = parallel(4);
        balanced.layer_partition = vec![12, 11, 11, 11];
        assert_eq!(
            stage_ranges(45, &balanced).unwrap(),
            [(0, 12), (12, 23), (23, 34), (34, 45)]
        );
        assert_eq!(stage_ranges(45, &parallel(4)).unwrap(), pp_indices(45, 4));
        for bad in [vec![12, 11, 11], vec![12, 11, 11, 12], vec![0, 15, 15, 15]] {
            let mut wrong = parallel(4);
            wrong.layer_partition = bad;
            let error = stage_ranges(45, &wrong).unwrap_err();
            assert!(error.to_string().contains("layer_partition"), "{error}");
        }
        // A stage of only dense KDA layers has no DSA layer to hold their state.
        let mut no_dsa = parallel(4);
        no_dsa.layer_partition = vec![3, 14, 14, 14];
        let error = kda_group_count(&model_cfg(), &stage_ranges(45, &no_dsa).unwrap()).unwrap_err();
        assert!(error.to_string().contains("no DSA layer"), "{error}");
    }

    #[test]
    fn invalid_pipelines_fail_closed() {
        let model = model_cfg();
        for pp_size in [0_u16, 46] {
            let error = stage_ranges(45, &parallel(pp_size)).unwrap_err();
            assert!(error.to_string().contains("pp_size"), "{error}");
        }
        // From PP12 stage 0 (layers 0-2 or fewer) has KDA layers and no DSA.
        for pp_size in [12_u16, 15, 45] {
            let error = kda_group_count(&model, &stage_ranges(45, &parallel(pp_size)).unwrap()).unwrap_err();
            assert!(error.to_string().contains("no DSA layer"), "{error}");
        }
    }

    #[test]
    fn input_validation_matches_the_tp_graph() {
        let model = built(4);
        let group = |pairs: Vec<(u32, u32)>| ArchGroupInput {
            batch_tokens: pairs.iter().map(|&(_, append)| append).sum(),
            prefill_tokens: pairs.iter().map(|&(_, append)| append).sum(),
            decode_tokens: 0,
            prefill_chunk_pairs: pairs,
            decode_kv_lens: Vec::new(),
            total_kv_len: 0,
        };
        let one = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(vec![(0, 4_096)])],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        assert!(model.check_input(&one).is_ok());
        assert!(model.stages()[2].check_input(&one).is_ok());
        let too_long = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(vec![(131_000, 4_096)])],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        assert!(model.check_input(&too_long).is_err());
    }
}
