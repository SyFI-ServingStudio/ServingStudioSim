//! DeepInfer's RMSNorm with the fused MXFP8 cast (`norm` with
//! `get_fp8_cast_params()`), one `_norm_kernel` launch: `q_a_norm` and the
//! attention layer norm after a shifted mHC pre. With `residual` the same
//! launch first adds the residual stream and writes the sum back (MiniMax-M4's
//! attention input norm). The query is the row count.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::mega_moe::token_points;
use crate::sweep::SweepGrid;
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RmsNormMxfp8KernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden: u32,
    pub return_bf16: bool,
    /// Residual added first and the sum written back. Python's optional
    /// `residual` arg: sent only when set, so plain-norm rows keep their keys.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub residual: bool,
    /// Python's optional `extra_sf_layout` (`mega_moe`: the scales written a
    /// second time in MegaMoE's shared-expert layout). Sent only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_sf_layout: Option<String>,
    /// Python's optional `nvfp4_out`: the same launch also writes MegaMoE's
    /// routed NVFP4 copy. Sent only when set.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub nvfp4_out: bool,
    #[compute_dtype]
    pub dtype: DType,
    /// Largest per-GPU row count the deployment runs. Bounds the axis only.
    pub max_tokens_per_rank: u32,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct RmsNormMxfp8KernelInput {
    pub num_tokens: u32,
}

pub struct RmsNormMxfp8Spec;

impl KernelSpec for RmsNormMxfp8Spec {
    type Config = RmsNormMxfp8KernelConfig;
    type Input = RmsNormMxfp8KernelInput;

    const KIND: KernelKind = "rms_norm_mxfp8";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![token_points(config.max_tokens_per_rank)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            config.max_tokens_per_rank >= 1,
            "max_tokens_per_rank must be positive"
        );
        Ok(())
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            let payload = ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("hidden", config.hidden)
                .with("return_bf16", config.return_bf16)
                .with("dtype", config.dtype.as_str());
            let payload = if config.residual { payload.with("residual", true) } else { payload };
            let payload = if config.nvfp4_out { payload.with("nvfp4_out", true) } else { payload };
            match config.extra_sf_layout.as_deref() {
                Some(layout) if layout != "none" => payload.with("extra_sf_layout", layout),
                _ => payload,
            }
        })
    }
}

register_kernel!(RmsNormMxfp8Kernel, RmsNormMxfp8Spec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> RmsNormMxfp8KernelConfig {
        RmsNormMxfp8KernelConfig {
            backends: vec!["tilelang"],
            gpu_name: "NVIDIA B200".to_string(),
            hidden: 1280,
            return_bf16: false,
            residual: false,
            extra_sf_layout: None,
            nvfp4_out: false,
            dtype: DType::Bf16,
            max_tokens_per_rank: 65536,
        }
    }

    #[test]
    fn enumerate_emits_every_python_arg() {
        let config = config();
        let grid = RmsNormMxfp8Spec::sweep_grid(&config);
        let payloads = RmsNormMxfp8Spec::enumerate(&config, &grid, "tilelang");
        let mut names: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            ["backend", "dtype", "hidden", "num_tokens", "return_bf16"]
        );
        assert!(payloads.len() <= 500);
    }

    #[test]
    fn residual_key_sent_only_when_set() {
        // A plain norm must not send `residual` (DSv4.1 rows were keyed without it);
        // a residual norm must, or it would be priced from the plain row.
        let mut config = config();
        let grid = RmsNormMxfp8Spec::sweep_grid(&config);
        let plain = RmsNormMxfp8Spec::enumerate(&config, &grid, "tilelang");
        assert!(!plain[0].fields().contains_key("residual"));
        config.residual = true;
        let with_residual = RmsNormMxfp8Spec::enumerate(&config, &grid, "tilelang");
        assert_eq!(
            with_residual[0].fields().get("residual"),
            Some(&serde_json::Value::from(true))
        );
    }

    #[test]
    fn extra_sf_layout_sent_only_when_set() {
        // Rows keyed before the field existed must keep their keys; the MegaMoE
        // copy must not be priced from the row without the second scale write.
        let mut config = config();
        let grid = RmsNormMxfp8Spec::sweep_grid(&config);
        config.extra_sf_layout = Some("none".to_string());
        let none = RmsNormMxfp8Spec::enumerate(&config, &grid, "tilelang");
        assert!(!none[0].fields().contains_key("extra_sf_layout"));
        config.extra_sf_layout = Some("mega_moe".to_string());
        let mega = RmsNormMxfp8Spec::enumerate(&config, &grid, "tilelang");
        assert_eq!(
            mega[0].fields().get("extra_sf_layout"),
            Some(&serde_json::Value::from("mega_moe"))
        );
    }

    #[test]
    fn nvfp4_out_sent_only_when_set() {
        // Rows keyed before the field existed keep their keys; the launch that also
        // writes the routed NVFP4 copy must not be priced from the row without it.
        let mut config = config();
        let grid = RmsNormMxfp8Spec::sweep_grid(&config);
        let plain = RmsNormMxfp8Spec::enumerate(&config, &grid, "tilelang");
        assert!(!plain[0].fields().contains_key("nvfp4_out"));
        config.nvfp4_out = true;
        let fused = RmsNormMxfp8Spec::enumerate(&config, &grid, "tilelang");
        assert_eq!(fused[0].fields().get("nvfp4_out"), Some(&serde_json::Value::from(true)));
    }

    #[test]
    fn plain_config_serializes_without_the_optional_fields() {
        // The run's cost manifest records each config: a plain norm must keep the
        // record it had before these fields existed; a fused one must show them.
        let mut config = config();
        let plain = serde_json::to_value(&config).unwrap();
        for key in ["residual", "extra_sf_layout", "nvfp4_out"] {
            assert!(plain.get(key).is_none(), "{key}");
        }
        config.residual = true;
        config.nvfp4_out = true;
        config.extra_sf_layout = Some("mega_moe".to_string());
        let fused = serde_json::to_value(&config).unwrap();
        assert_eq!(fused["residual"], serde_json::json!(true));
        assert_eq!(fused["extra_sf_layout"], serde_json::json!("mega_moe"));
    }
}
