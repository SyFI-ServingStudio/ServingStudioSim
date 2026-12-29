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

use std::path::Path;

use anyhow::{ensure, Context, Result};
use model_shared::spec::ModelSpec;

pub use glm52_sglang_nvfp4_tp_dsa_moe::Glm52SglangNvfp4TpDsaMoe;
pub use glm52_vllm_dsa_moe::Glm52VllmDsaMoe;
pub use glm52_vllm_nvfp4_dp_attn_dsa_moe::Glm52VllmNvfp4DpAttnDsaMoe;
pub use glm52_vllm_nvfp4_dsa_moe::Glm52VllmNvfp4DsaMoe;
pub use glm52_vllm_nvfp4_dsa_moe_speculative::Glm52VllmNvfp4DsaMoeSpeculative;
pub use glm52_vllm_nvfp4_pp_dsa_moe::Glm52VllmNvfp4PpDsaMoe;
pub use glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2::Glm53VllmNvfp4DpAttnEpMoeDflash2;
pub use glm53_vllm_nvfp4_dsa_moe_dflash2::Glm53VllmNvfp4DsaMoeDflash2;

use crate::config::Glm52ModelCfg;

/// The `mtp_mode` choices ([`Glm52MtpMode`](crate::config::Glm52MtpMode)'s serde names).
pub const MTP_MODES: [&str; 3] = ["off", "full_index", "index_share"];

/// The checkpoint's config. Layers cannot be cut or scaled: the full-index and dense/sparse schedules are tied to layer numbers.
pub fn model_cfg(spec: &ModelSpec) -> Result<Glm52ModelCfg> {
    ensure!(
        spec.num_layers.is_none() && spec.sim_num_layers.is_none(),
        "the GLM-5.2 / 5.3 graph rejects num_layers/sim_num_layers overrides; the exact heterogeneous 78-layer schedule is required"
    );
    Glm52ModelCfg::from_json(Path::new(&spec.model_config))
}

/// [`model_cfg`] of an NVFP4 arch, which itself says how the routed weights are quantized.
pub fn nvfp4_model_cfg(spec: &ModelSpec) -> Result<Glm52ModelCfg> {
    ensure!(!spec.fp8, "a GLM NVFP4 arch requires fp8=false; it encodes the routed weights itself");
    model_cfg(spec).context("loading exact GLM NVFP4 config")
}

/// Sparse (MoE) layers in the checkpoint's own layer schedule. An expert-popularity profile is keyed by this count.
pub fn num_sparse_layers(model: &Glm52ModelCfg) -> u32 {
    model.mlp_layer_types.iter().filter(|kind| kind.as_str() == "sparse").count() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> ModelSpec {
        let model_config = model_testing::test_support::config_file("glm52.json").to_string_lossy().into_owned();
        ModelSpec { model_config, num_layers: None, sim_num_layers: None, fp8: false }
    }

    #[test]
    fn sparse_layer_count_matches_the_checkpoint_schedule() {
        // A popularity profile is keyed by MoE layers, not decoder layers. GLM's first three are dense.
        let model = model_cfg(&spec()).unwrap();
        assert_eq!(model.num_layers, 78);
        assert_eq!(num_sparse_layers(&model), 75);
    }

    #[test]
    fn model_spec_loads_exact_identity_and_rejects_layer_overrides() {
        let model = model_cfg(&spec()).unwrap();
        assert_eq!(model.num_experts.get(), 256);
        assert_eq!(model.full_index_layers.len(), 21);
        assert_eq!(model_cfg(&ModelSpec { fp8: true, ..spec() }).unwrap().dtype, model.dtype);
        for (num_layers, sim_num_layers) in [(Some(78), None), (None, Some(78))] {
            let error = model_cfg(&ModelSpec { num_layers, sim_num_layers, ..spec() }).unwrap_err();
            assert!(error.to_string().contains("rejects num_layers/sim_num_layers"));
        }
    }
}
