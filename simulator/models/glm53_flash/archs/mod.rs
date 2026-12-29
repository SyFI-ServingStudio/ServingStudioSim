//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model. How the model computes is in [`programs`](crate::programs).

mod glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2;
mod glm53_flash_vllm_fp8_dp_attn_ep_moe;
mod glm53_flash_vllm_fp8_kda_dsa_moe;
mod glm53_flash_vllm_fp8_pp_kda_dsa_moe;
mod glm53_flash_vllm_nvfp4_dp_attn_ep_moe;
mod glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2;
mod glm53_flash_vllm_nvfp4_kda_dsa_moe;
mod glm53_flash_vllm_nvfp4_pp_kda_dsa_moe;

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use contract::weight_layout::WeightLayout;
use contract::DsaCpScope;
use model_shared::dflash2_draft::checkpoint::GLM53_FLASH_DFLASH2;
use model_shared::spec::ModelSpec;
use kernel::bridge::DType;

pub use glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2;
pub use glm53_flash_vllm_fp8_dp_attn_ep_moe::Glm53FlashVllmFp8DpAttnEpMoe;
pub use glm53_flash_vllm_fp8_kda_dsa_moe::Glm53FlashVllmFp8KdaDsaMoe;
pub use glm53_flash_vllm_fp8_pp_kda_dsa_moe::Glm53FlashVllmFp8PpKdaDsaMoe;
pub use glm53_flash_vllm_nvfp4_dp_attn_ep_moe::Glm53FlashVllmNvfp4DpAttnEpMoe;
pub use glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2;
pub use glm53_flash_vllm_nvfp4_kda_dsa_moe::Glm53FlashVllmNvfp4KdaDsaMoe;
pub use glm53_flash_vllm_nvfp4_pp_kda_dsa_moe::Glm53FlashVllmNvfp4PpKdaDsaMoe;

use crate::config::{dflash2_draft_weights, Glm53FlashKernelPath, Glm53FlashModelCfg, Glm53FlashQuant, Glm53FlashWeightPlacement};

/// The exact config, which must declare the arch's quantization (`fp8: true` exactly for the FP8 block checkpoint).
fn checkpoint_config(spec: &ModelSpec, quant: Glm53FlashQuant) -> Result<Glm53FlashModelCfg> {
    ensure!(
        spec.num_layers.is_none() && spec.sim_num_layers.is_none(),
        "GLM-5.3-Flash architecture rejects num_layers/sim_num_layers overrides; the exact hybrid 45-layer schedule is required"
    );
    let model = Glm53FlashModelCfg::from_json(Path::new(&spec.model_config)).context("loading GLM-5.3-Flash config")?;
    ensure!(
        model.quant == quant,
        "{} declares a {} checkpoint, but the arch is the {} one",
        spec.model_config,
        model.quant.tag(),
        quant.tag()
    );
    ensure!(
        spec.fp8 == (quant == Glm53FlashQuant::Fp8Block),
        "GLM-5.3-Flash {}: set fp8: {}",
        quant.tag(),
        quant == Glm53FlashQuant::Fp8Block
    );
    Ok(model)
}

fn checked_kernel_path(path: Glm53FlashKernelPath) -> Result<Glm53FlashKernelPath> {
    ensure!(path.indexer_max_logits_mb != 0, "indexer_max_logits_mb must be positive");
    Ok(path)
}

/// What the `dsa_context_parallel` and `layer_context_parallel` params compile.
fn context_parallel_scope(dsa: bool, layer: bool) -> Result<Option<DsaCpScope>> {
    Ok(match (layer, dsa) {
        (true, true) => Some(DsaCpScope::Layer),
        (true, false) => bail!("layer_context_parallel needs dsa_context_parallel"),
        (false, true) => Some(DsaCpScope::Dsa),
        (false, false) => None,
    })
}

/// The weights of the target and of one DFlash2 draft per attention DP rank.
fn dflash2_weight_layout(model: &Glm53FlashModelCfg, ep_size: u16, kda_tp_gpus: u16, kda_state_dtype: DType) -> WeightLayout {
    let target = model.weight_layout(&Glm53FlashWeightPlacement {
        kda_state_dtype: kda_state_dtype.as_str(),
        ..Glm53FlashWeightPlacement::data_parallel(ep_size.into(), kda_tp_gpus.into())
    });
    target.with_draft(dflash2_draft_weights(&GLM53_FLASH_DFLASH2, ep_size.into(), "fp8_e4m3"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel::PerfApiBridge;
    use model_testing::test_support::config_file;
    use serde_json::json;

    #[test]
    fn glm53_flash_kernel_path_reads_the_layout_params() {
        // Kernel backends are not arch params (the run config's
        // `backends` override picks them); only the layout params are.
        let path = |extra: serde_json::Value| {
            let mut params = json!({ "model_config": "", "fp8": false, "pp_size": 8, "routing": "uniform" });
            params.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let arch: Glm53FlashVllmNvfp4PpKdaDsaMoe = serde_json::from_value(params).unwrap();
            checked_kernel_path(Glm53FlashKernelPath {
                mla_layout_copies: arch.mla_layout_copies,
                kda_qkv_copies: arch.kda_qkv_copies,
                indexer_max_logits_mb: arch.indexer_max_logits_mb,
            })
        };
        assert_eq!(path(json!({})).unwrap(), Glm53FlashKernelPath::default());
        let current = path(json!({ "mla_layout_copies": false })).unwrap();
        assert!(!current.mla_layout_copies);
        let copying = path(json!({ "kda_qkv_copies": true })).unwrap();
        assert!(copying.kda_qkv_copies && !current.kda_qkv_copies);
        assert!(path(json!({ "indexer_max_logits_mb": 0 })).is_err());
    }

    /// A GLM-5.3-Flash arch builds only the checkpoint whose precision its tag
    /// names: the FP8 and NVFP4 tags share one graph, so a mismatch would
    /// otherwise build silently at the wrong precision.
    #[test]
    fn glm53_flash_tags_reject_the_other_checkpoint() {
        let bridge = PerfApiBridge::structure_only();
        let params = |config: &str, fp8: bool| json!({ "model_config": config_file(config), "fp8": fp8, "routing": "uniform" });
        let nvfp4 = |config: &str, fp8: bool| {
            let arch: Glm53FlashVllmNvfp4KdaDsaMoe = serde_json::from_value(params(config, fp8)).unwrap();
            arch.build("test".into(), "NVIDIA B200", &bridge).map(|_| ())
        };
        let fp8 = |config: &str, fp8: bool| {
            let arch: Glm53FlashVllmFp8KdaDsaMoe = serde_json::from_value(params(config, fp8)).unwrap();
            arch.build("test".into(), "NVIDIA B200", &bridge).map(|_| ())
        };
        nvfp4("glm53_flash_nvfp4.json", false).unwrap();
        fp8("glm53_flash.json", true).unwrap();
        let wrong = nvfp4("glm53_flash.json", false).unwrap_err().to_string();
        assert!(wrong.contains("declares a fp8 checkpoint"), "{wrong}");
        assert!(fp8("glm53_flash_nvfp4.json", true).is_err());
        assert!(nvfp4("glm53_flash_nvfp4.json", true).is_err());
    }
}
