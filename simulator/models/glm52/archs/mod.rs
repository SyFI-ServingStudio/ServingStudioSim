//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model. How the model computes is in [`programs`](crate::programs).

mod glm52_sglang_nvfp4_tp_dsa_moe;
mod glm52_vllm_dsa_moe;
mod glm52_vllm_nvfp4_dp_attn_dsa_moe;
mod glm52_vllm_nvfp4_dsa_moe;
mod glm52_vllm_nvfp4_dsa_moe_speculative;
mod glm52_vllm_nvfp4_pp_dsa_moe;
mod glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2;
mod glm53_vllm_nvfp4_dsa_moe_dflash2;
mod glm54_vllm_nvfp4_dp_attn_ep_moe;
mod glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2;

use std::path::Path;

use anyhow::{Context, Result};
use model_shared::spec::{refuse_unread, CheckpointFormat, ModelSpec};

pub use glm52_sglang_nvfp4_tp_dsa_moe::Glm52SglangNvfp4TpDsaMoe;
pub use glm52_vllm_dsa_moe::Glm52VllmDsaMoe;
pub use glm52_vllm_nvfp4_dp_attn_dsa_moe::Glm52VllmNvfp4DpAttnDsaMoe;
pub use glm52_vllm_nvfp4_dsa_moe::Glm52VllmNvfp4DsaMoe;
pub use glm52_vllm_nvfp4_dsa_moe_speculative::Glm52VllmNvfp4DsaMoeSpeculative;
pub use glm52_vllm_nvfp4_pp_dsa_moe::Glm52VllmNvfp4PpDsaMoe;
pub use glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2::Glm53VllmNvfp4DpAttnEpMoeDflash2;
pub use glm53_vllm_nvfp4_dsa_moe_dflash2::Glm53VllmNvfp4DsaMoeDflash2;
pub use glm54_vllm_nvfp4_dp_attn_ep_moe::Glm54VllmNvfp4DpAttnEpMoe;
pub use glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2::Glm54VllmNvfp4DpAttnEpMoeDflash2;

use crate::config::Glm52ModelCfg;

/// The `mtp_mode` choices ([`Glm52MtpMode`](crate::config::Glm52MtpMode)'s serde names).
pub const MTP_MODES: [&str; 3] = ["off", "full_index", "index_share"];

/// The config of a checkpoint whose weights are in `format`. Layers cannot be cut: the full-index and dense/sparse schedules are tied to
/// layer numbers.
pub fn model_cfg(spec: &ModelSpec, format: CheckpointFormat) -> Result<Glm52ModelCfg> {
    spec.require_weights(format)?;
    spec.require_full_depth()?;
    Glm52ModelCfg::from_json(Path::new(&spec.model_config)).context("loading the GLM config")
}

/// Sparse (MoE) layers in the checkpoint's own layer schedule. An expert-popularity profile is keyed by this count.
pub fn num_sparse_layers(model: &Glm52ModelCfg) -> u32 {
    model.mlp_layer_types.iter().filter(|kind| kind.as_str() == "sparse").count() as u32
}

/// `indexer_shard_candidates`: 2048 is the exact merge of the shards' top-2048.
fn indexer_shard_candidates(min_context: Option<u32>, candidates: Option<u32>) -> Result<u32> {
    if min_context.is_none() {
        refuse_unread("the indexer is not sharded without indexer_shard_min_context", &[("indexer_shard_candidates", candidates.is_some())])?;
    }
    Ok(candidates.unwrap_or(2_048))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> ModelSpec {
        let model_config = model_testing::test_support::config_file("glm52.json").to_string_lossy().into_owned();
        ModelSpec { model_config, num_layers: None, fp8: false }
    }

    #[test]
    fn sparse_layer_count_matches_the_checkpoint_schedule() {
        // A popularity profile is keyed by MoE layers, not decoder layers. GLM's first three are dense.
        let model = model_cfg(&spec(), CheckpointFormat::Unquantized).unwrap();
        assert_eq!(model.num_layers, 78);
        assert_eq!(num_sparse_layers(&model), 75);
    }

    #[test]
    fn model_spec_loads_exact_identity_and_rejects_layer_overrides() {
        let model = model_cfg(&spec(), CheckpointFormat::Unquantized).unwrap();
        assert_eq!(model.num_experts.get(), 256);
        assert_eq!(model.full_index_layers.len(), 21);
        let error = model_cfg(&ModelSpec { num_layers: Some(78), ..spec() }, CheckpointFormat::Unquantized).unwrap_err();
        assert!(error.to_string().contains("rejects num_layers"));
        let error = model_cfg(&spec(), CheckpointFormat::Nvfp4).unwrap_err();
        assert!(error.to_string().contains("declares Unquantized weights"), "{error}");
    }

    #[test]
    fn an_option_that_nothing_reads_is_refused_by_name() {
        assert_eq!(indexer_shard_candidates(Some(131_072), None).unwrap(), 2_048);
        assert!(indexer_shard_candidates(None, Some(1_024)).unwrap_err().to_string().starts_with("indexer_shard_candidates"));
    }
}
