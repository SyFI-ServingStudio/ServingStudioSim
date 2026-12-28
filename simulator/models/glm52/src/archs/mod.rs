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
use std::sync::Arc;

use anyhow::{ensure, Context, Error, Result};
use engine::model::spec::ModelSpec;
use engine::op::hisparse::{HisparseConfig, HisparsePrefill, KernelModel, MissTable};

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

/// The `hisparse_*` params of the data-parallel archs.
struct HisparseParams<'a> {
    buffer_tokens: Option<u32>,
    top_k: Option<u32>,
    host_dram_gb_per_node: Option<f64>,
    gpus_per_node: Option<u16>,
    h2d_gb_per_s: Option<f64>,
    exposed_io_fraction: Option<f64>,
    intra_step_overlap: Option<f64>,
    miss_table: Option<&'a str>,
    kernel_model: Option<&'a str>,
    prefill: Option<&'a str>,
}

impl HisparseParams<'_> {
    /// `None` unless `hisparse_buffer_tokens` is set.
    fn config(self) -> Result<Option<HisparseConfig>> {
        let Some(buffer_tokens) = self.buffer_tokens else {
            return Ok(None);
        };
        let defaults = HisparseConfig::default();
        let config = HisparseConfig {
            buffer_tokens,
            top_k: self.top_k.unwrap_or(defaults.top_k),
            host_dram_gb_per_node: self.host_dram_gb_per_node.unwrap_or(defaults.host_dram_gb_per_node),
            gpus_per_node: self.gpus_per_node.or(defaults.gpus_per_node),
            h2d_gb_per_s: self.h2d_gb_per_s.unwrap_or(defaults.h2d_gb_per_s),
            exposed_io_fraction: self.exposed_io_fraction.unwrap_or(defaults.exposed_io_fraction),
            intra_step_overlap: self.intra_step_overlap.unwrap_or(defaults.intra_step_overlap),
            miss_table: self.miss_table.map(MissTable::load).transpose().map_err(Error::msg)?.map(Arc::new),
            kernel_model: self.kernel_model.map(|path| KernelModel::load(path, buffer_tokens)).transpose().map_err(Error::msg)?,
            prefill: HisparsePrefill::parse(self.prefill).map_err(Error::msg)?,
        };
        config.validate().map_err(Error::msg)?;
        Ok(Some(config))
    }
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
