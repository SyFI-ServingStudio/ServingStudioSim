//! Rotates the RoPE half of MLA queries and packs it with the latent half, already
//! projected to the key latent, as one FP8 query under one static scale.
//!
//! With index heads the same launch also rotates and quantizes a sparse indexer
//! query and scales its head weights, so a layer with an indexer and one without
//! are two configs.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MlaQueryRopeFp8QuantKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query heads per row.
    pub num_heads: Dim,
    /// Latent width per head.
    pub latent_dim: Dim,
    /// Rotated width per head.
    pub rope_dim: Dim,
    /// Indexer query heads; 0 when the launch has none.
    pub num_index_heads: Dim,
    /// Indexer width per head; 0 when the launch has none.
    pub index_head_dim: Dim,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MlaQueryRopeFp8QuantKernelInput {
    pub num_tokens: u32,
}

pub struct MlaQueryRopeFp8QuantSpec;

impl KernelSpec for MlaQueryRopeFp8QuantSpec {
    type Config = MlaQueryRopeFp8QuantKernelConfig;
    type Input = MlaQueryRopeFp8QuantKernelInput;

    const KIND: KernelKind = "mla_query_rope_fp8_quant";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        let (heads, width) = (config.num_index_heads.get(), config.index_head_dim.get());
        anyhow::ensure!((heads > 0) == (width > 0), "an indexer query needs both sizes or neither, got {heads} heads of {width}");
        anyhow::ensure!(
            [&config.num_heads, &config.latent_dim, &config.rope_dim].iter().all(|size| size.get() > 0),
            "mla_query_rope_fp8_quant needs a positive head count, latent_dim and rope_dim"
        );
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Bf16 query in and FP8 query out, the indexer's too.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let elements = config.num_heads.get() * (config.latent_dim.get() + config.rope_dim.get()) + config.num_index_heads.get() * config.index_head_dim.get();
        grid.too_large_to_profile(|cell| cell[0] * 3.0 * f64::from(elements))
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_heads", config.num_heads.get())
                .with("latent_dim", config.latent_dim.get())
                .with("rope_dim", config.rope_dim.get())
                .with("num_index_heads", config.num_index_heads.get())
                .with("index_head_dim", config.index_head_dim.get())
        })
    }
}

register_kernel!(MlaQueryRopeFp8QuantKernel, MlaQueryRopeFp8QuantSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(num_index_heads: u32, index_head_dim: u32) -> MlaQueryRopeFp8QuantKernelConfig {
        MlaQueryRopeFp8QuantKernelConfig {
            backends: vec!["vllm_cutedsl"],
            gpu_name: "NVIDIA B200".into(),
            num_heads: 64.into(),
            latent_dim: 512.into(),
            rope_dim: 64.into(),
            num_index_heads: num_index_heads.into(),
            index_head_dim: index_head_dim.into(),
        }
    }

    /// Catches a payload that differs from the Python args, which would miss every row.
    #[test]
    fn payload_matches_the_python_args() {
        let rows = MlaQueryRopeFp8QuantSpec::enumerate(&config(32, 128), &SweepGrid::new(vec![Axis::values([2048])]), "vllm_cutedsl");
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({
                "backend": "vllm_cutedsl", "num_tokens": 2048, "num_heads": 64, "latent_dim": 512, "rope_dim": 64,
                "num_index_heads": 32, "index_head_dim": 128,
            })
        );
    }

    #[test]
    fn half_an_indexer_is_an_error() {
        let valid = |heads, width| MlaQueryRopeFp8QuantSpec::validate_config(&config(heads, width)).is_ok();
        assert!(valid(0, 0) && valid(32, 128));
        assert!(!valid(32, 0) && !valid(0, 128));
    }
}
