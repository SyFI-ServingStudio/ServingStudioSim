//! From an arch selector to its Unison model. The mapping from tag to build function is only here.
//!
//! To add an arch, add a line to the `match` of its contract. The model only implements the worker's contract ([`IterwiseUnifiedModel`] /
//! [`SpeculativeUnifiedModel`]); deployment, worker and selector need no change. A tag or option without a program is a build error.
//!
//! The arch's `build` in `simulator/models/<name>/archs/` reads the model config, resolves the layout, expert demand and weights, and
//! builds the program. The Unison model does its own batch check (`check_input`) and gives its own KV layout.

use std::sync::Arc;

use anyhow::{bail, ensure, Result};

use crate::arch_selector::config::{AttnArchSel, FfnArchSel, IterArchSel};
use contract::{IterwiseUnifiedModel, PrefixRedistribution, SpeculativeUnifiedModel};
use contract::kv_layout::{KvCacheLayout, PipelineKvShares};
use kernel::PerfApiBridge;
use crate::models::qwen3_moe::layerwise::{UnisonQwen3AttnLayerwiseModel, UnisonQwen3FfnLayerwiseModel};

/// A model of plain iterations (one row per decode request). For a pipeline arch it is one iteration run through all stages in turn, for
/// offline prediction.
pub fn iterwise(sel: &IterArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<Arc<dyn IterwiseUnifiedModel>> {
    let name = name.to_string();
    Ok(match sel {
        IterArchSel::Llama3Dense(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Llama3DenseTp(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Llama3DpAttnTpFfn(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Llama3VllmNeuronTp(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Qwen3MoeDpAttnEpFfn(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Qwen3MoeFp8DpAttnEpFfn(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Qwen3VllmMoeDpAttnEpFfn(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Qwen36Local(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Qwen35VllmNvfp4GdnDense(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::InklingVllmNvfp4RelAttnMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MimoV2VllmFp8SwaMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashVllmFp8KdaDsaMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashVllmNvfp4KdaDsaMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashVllmFp8DpAttnEpMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::ErgoVllmMxfp4TpAttnEpMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV4Vllm(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV4VllmSerialStreams(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV41Vllm(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV41VllmSerialStreams(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV41VllmDpAttnEpMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm52VllmDsaMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm52VllmNvfp4DsaMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm52VllmNvfp4DpAttnDsaMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm54VllmNvfp4DpAttnEpMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm52SglangNvfp4TpDsaMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4Pp(arch) => Arc::new(arch.build_whole(name, gpu, bridge)?),
        IterArchSel::ErgoVllmMxfp4Pp { .. }
        | IterArchSel::Glm52VllmNvfp4PpDsaMoe { .. }
        | IterArchSel::DeepseekV41VllmPp { .. }
        | IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. }
        | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. } => pipeline(sel, gpu, &name, bridge)?.whole.expect("these pipelines run their own stages in turn"),
        // Without a draft these three run the target alone.
        IterArchSel::MinimaxM4TpAttnEpMoeDspark(arch) if arch.draft_tokens == 0 => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4DpAttnEpMoeDspark(arch) if arch.draft_tokens == 0 => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4OwnerAttnEpMoeDspark(arch) if arch.draft_tokens == 0 => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4CpPrefillEpMoe(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        other => bail!(not_built(other, "iter-wise model (one that drafts builds as a speculative model)")),
    })
}

/// A speculative decoding model: the target model's verify pass plus the draft.
pub fn speculative(sel: &IterArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<Arc<dyn SpeculativeUnifiedModel>> {
    let name = name.to_string();
    Ok(match sel {
        IterArchSel::KimiK31VllmNvfp4TpAttnEpMoeDspark(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4TpAttnEpMoeDspark(arch) if arch.draft_tokens > 0 => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4DpAttnEpMoeDspark(arch) if arch.draft_tokens > 0 => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4OwnerAttnEpMoeDspark(arch) if arch.draft_tokens > 0 => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4OfficialDcp8(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4OfficialTp7Batch(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV41SglangDspark(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV41VllmDspark(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV41VllmDpAttnEpMoeDspark(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm52VllmNvfp4DsaMoeSpeculative(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53VllmNvfp4DsaMoeDflash2(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53VllmNvfp4DpAttnEpMoeDflash2(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm54VllmNvfp4DpAttnEpMoeDflash2(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Hy41FlashSglangNvfp4Dfly(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        IterArchSel::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative(arch) => Arc::new(arch.build(name, gpu, bridge)?),
        other => bail!(not_built(other, "speculative model")),
    })
}

/// A pipeline-parallel model, split into what a `pp` deployment needs.
pub struct UnisonPipeline {
    pub stages: Vec<Arc<dyn IterwiseUnifiedModel>>,
    /// The cache of the tightest stage, which the head of the pipeline sizes its capacity by.
    pub kv_cache_layout: KvCacheLayout,
    pub kv_shares: PipelineKvShares,
    /// Bytes per token sent to the next stage, when the stages do not report it themselves (`pipeline_send_bytes`).
    pub activation_bytes_per_token: u64,
    /// One iteration through all stages in turn. None for MiniMax-M4: it takes a program of its own, which [`iterwise`] compiles.
    pub whole: Option<Arc<dyn IterwiseUnifiedModel>>,
}

pub fn pipeline(sel: &IterArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<UnisonPipeline> {
    let name = name.to_string();
    macro_rules! parts {
        ($pipeline:expr) => {
            parts!($pipeline, |pipeline| Some(Arc::new(pipeline) as Arc<dyn IterwiseUnifiedModel>))
        };
        ($pipeline:expr, $whole:expr) => {{
            let pipeline = $pipeline;
            UnisonPipeline {
                stages: pipeline.stages().iter().map(|stage| Arc::clone(stage) as Arc<dyn IterwiseUnifiedModel>).collect(),
                kv_cache_layout: pipeline.pipeline_kv_cache_layout(),
                kv_shares: pipeline.pipeline_kv_shares(),
                activation_bytes_per_token: pipeline.activation_bytes_per_token(),
                whole: $whole(pipeline),
            }
        }};
    }
    Ok(match sel {
        IterArchSel::ErgoVllmMxfp4Pp(arch) => parts!(arch.build(name, gpu, bridge)?),
        IterArchSel::MinimaxM4Pp(arch) => parts!(arch.build(name, gpu, bridge)?, |_| None),
        IterArchSel::Glm52VllmNvfp4PpDsaMoe(arch) => parts!(arch.build(name, gpu, bridge)?),
        IterArchSel::DeepseekV41VllmPp(arch) => parts!(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe(arch) => parts!(arch.build(name, gpu, bridge)?),
        IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe(arch) => parts!(arch.build(name, gpu, bridge)?),
        whole => one_stage(iterwise(whole, gpu, &name, bridge)?)?,
    })
}

/// Fail for a model whose cache `worker` does not keep: shared between its
/// attention ranks, or split with host memory.
pub fn ensure_plain_cache(model: &dyn IterwiseUnifiedModel, worker: &str) -> Result<()> {
    ensure!(
        model.prefix_redistribution() == PrefixRedistribution::None && model.kv_host_offload().is_none(),
        "{worker} keeps no prefix shared between attention ranks and no cache split with host memory"
    );
    Ok(())
}

/// A model with no pipeline-parallel form, as a pipeline of one stage.
fn one_stage(model: Arc<dyn IterwiseUnifiedModel>) -> Result<UnisonPipeline> {
    ensure_plain_cache(&*model, "a pipeline worker")?;
    let layout = model.kv_cache_layout();
    Ok(UnisonPipeline {
        kv_shares: PipelineKvShares::without_copies(vec![layout.clone()]),
        kv_cache_layout: layout,
        activation_bytes_per_token: 0,
        whole: Some(Arc::clone(&model)),
        stages: vec![model],
    })
}

/// The attention side of a deployment that separates attention and FFN (AFD).
pub fn attention_side(sel: &AttnArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen3AttnLayerwiseModel> {
    let AttnArchSel::Qwen3AttnTp(arch) = sel;
    arch.build(name.to_string(), gpu, bridge)
}

/// The FFN side of AFD.
pub fn ffn_side(sel: &FfnArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen3FfnLayerwiseModel> {
    let name = name.to_string();
    match sel {
        FfnArchSel::Qwen3FfnMoe(arch) => arch.build(name, gpu, bridge),
        FfnArchSel::Qwen3Fp8FfnMoe(arch) => arch.build(name, gpu, bridge),
    }
}

fn not_built(sel: &IterArchSel, kind: &str) -> String {
    format!("this arch has no {kind}: {sel:?}")
}
