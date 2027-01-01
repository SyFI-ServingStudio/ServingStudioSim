//! One half of what follows MLA's down-projections, in one launch: with `q_dim`,
//! RMSNorm of the query latent and its FP8 group quantization; with `latent_dim` and
//! `rope_dim`, RMSNorm of the key-value latent, the key's RoPE and the write of both
//! to a paged cache. A layer runs one launch of each half, so it has two configs.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MlaNormRopeCacheWriteKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query latent width; 0 in the key-value half.
    pub q_dim: Dim,
    /// Key-value latent width; 0 in the query half.
    pub latent_dim: Dim,
    /// Rotated key width; 0 in the query half.
    pub rope_dim: Dim,
    /// Element type of the cached latent. The query half names it too.
    #[kv_dtype]
    pub cache_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MlaNormRopeCacheWriteKernelInput {
    pub num_tokens: u32,
}

pub struct MlaNormRopeCacheWriteSpec;

impl KernelSpec for MlaNormRopeCacheWriteSpec {
    type Config = MlaNormRopeCacheWriteKernelConfig;
    type Input = MlaNormRopeCacheWriteKernelInput;

    const KIND: KernelKind = "mla_norm_rope_cache_write";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // vLLM `glm_loop/common/ops/kernels.py` `norm_rope_quant`: q_dim % 512 == 0 and kv_dim == 512.
        let (q, latent, rope) = (config.q_dim.get(), config.latent_dim.get(), config.rope_dim.get());
        anyhow::ensure!(
            (q > 0 && q % 512 == 0 && (latent, rope) == (0, 0)) || (q, latent, rope) == (0, 512, 64),
            "mla_norm_rope_cache_write runs one half: q_dim in multiples of 512, or latent_dim 512 with rope_dim 64; got {q}, {latent}, {rope}"
        );
        anyhow::ensure!(
            config.cache_dtype == DType::Nvfp4E2m1,
            "mla_norm_rope_cache_write is measured with an nvfp4_e2m1 cache only, not {}",
            config.cache_dtype.as_str()
        );
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Bf16 rows in and, at most as wide, bf16 or FP8 rows out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let width = config.q_dim.get() + config.latent_dim.get() + config.rope_dim.get();
        grid.too_large_to_profile(|cell| cell[0] * 4.0 * f64::from(width))
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("q_dim", config.q_dim.get())
                .with("latent_dim", config.latent_dim.get())
                .with("rope_dim", config.rope_dim.get())
                .with("cache_dtype", config.cache_dtype.as_str())
        })
    }
}

register_kernel!(MlaNormRopeCacheWriteKernel, MlaNormRopeCacheWriteSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(q_dim: u32, latent_dim: u32, rope_dim: u32, cache_dtype: DType) -> MlaNormRopeCacheWriteKernelConfig {
        MlaNormRopeCacheWriteKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".into(),
            q_dim: q_dim.into(),
            latent_dim: latent_dim.into(),
            rope_dim: rope_dim.into(),
            cache_dtype,
        }
    }

    /// Catches a payload that differs from the Python args, which would miss every row.
    #[test]
    fn payload_matches_the_python_args() {
        let rows = MlaNormRopeCacheWriteSpec::enumerate(&config(0, 512, 64, DType::Nvfp4E2m1), &SweepGrid::new(vec![Axis::values([8])]), "vllm_triton");
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "vllm_triton", "num_tokens": 8, "q_dim": 0, "latent_dim": 512, "rope_dim": 64, "cache_dtype": "nvfp4_e2m1"})
        );
    }

    /// Catches one config standing for both launches of a layer, which no row measures.
    #[test]
    fn a_config_is_one_half() {
        let valid = |q, latent, rope, dtype| MlaNormRopeCacheWriteSpec::validate_config(&config(q, latent, rope, dtype)).is_ok();
        assert!(valid(2048, 0, 0, DType::Nvfp4E2m1) && valid(0, 512, 64, DType::Nvfp4E2m1));
        assert!(!valid(2048, 512, 64, DType::Nvfp4E2m1) && !valid(0, 0, 0, DType::Nvfp4E2m1) && !valid(2000, 0, 0, DType::Nvfp4E2m1));
        assert!(!valid(0, 512, 64, DType::Fp8E4m3));
    }
}
