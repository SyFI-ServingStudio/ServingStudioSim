//! Prefill indexer scoring and top-k in one kernel, without a logits matrix.
//!
//! Each SM scans every key of one block of [`BLOCK_ROWS`] query rows at a time, so the time is a staircase over the
//! queries, one step per wave of blocks (B200, 65,536 keys: 504 us at 1,024 rows, 507 at 1,184, 950 at 1,192). The query
//! axis holds both sides of the first steps; between later ones it interpolates over whole waves.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel, sm_count};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// Query rows of one block.
pub const BLOCK_ROWS: u32 = 8;
/// The most keys a launch takes.
pub const MAX_KEYS: u32 = 1 << 20;
/// Waves with both edges measured.
const STEPPED_WAVES: u32 = 4;
/// The last measured wave: 16,384 rows on the GPUs that run this kernel.
const LAST_WAVE: u32 = 14;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaMqaTopkPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    pub head_dim: Dim,
    pub top_k: u32,
    /// Of the queries and keys.
    #[compute_dtype]
    pub dtype: DType,
}

/// The last `num_queries` tokens of one request; the last of them sees `num_keys` keys.
#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct DsaMqaTopkPrefillKernelInput {
    pub num_queries: u32,
    pub num_keys: u32,
}

pub struct DsaMqaTopkPrefillSpec;

impl KernelSpec for DsaMqaTopkPrefillSpec {
    type Config = DsaMqaTopkPrefillKernelConfig;
    type Input = DsaMqaTopkPrefillKernelInput;

    const KIND: KernelKind = "dsa_mqa_topk_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        sm_count(&config.gpu_name)?;
        anyhow::ensure!([512, 1024, 2048].contains(&config.top_k), "dsa_mqa_topk_prefill selects 512, 1024 or 2048 keys, not {}", config.top_k);
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        let wave = BLOCK_ROWS * sm_count(&config.gpu_name).expect("validate_config checks the SM count");
        let steps = (1..STEPPED_WAVES).flat_map(|waves| [waves * wave, waves * wave + 1]);
        SweepGrid::new(vec![
            Axis::values([1].into_iter().chain(steps).chain([STEPPED_WAVES * wave, LAST_WAVE * wave])),
            Axis::values([32_768, 65_536, 131_072, 262_144, 524_288, MAX_KEYS]),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    /// Every query is one of the keys.
    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|num_queries, num_keys| num_queries > num_keys)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_queries, num_keys| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_queries", num_queries as u32)
                .with("num_keys", num_keys as u32)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("top_k", config.top_k)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(DsaMqaTopkPrefillKernel, DsaMqaTopkPrefillSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(gpu_name: &str, top_k: u32) -> DsaMqaTopkPrefillKernelConfig {
        DsaMqaTopkPrefillKernelConfig { backends: vec!["vllm_cuda"], gpu_name: gpu_name.into(), num_heads: 32.into(), head_dim: 128.into(), top_k, dtype: DType::Fp8E4m3 }
    }

    /// Catches a payload that differs from the Python args, which would miss every row.
    #[test]
    fn payload_matches_the_python_args() {
        let grid = SweepGrid::new(vec![Axis::values([2048]), Axis::values([65_536])]);
        let rows = DsaMqaTopkPrefillSpec::enumerate(&config("NVIDIA B200", 2048), &grid, "vllm_cuda");
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "vllm_cuda", "num_queries": 2048, "num_keys": 65536, "num_heads": 32, "head_dim": 128, "top_k": 2048, "dtype": "fp8_e4m3"})
        );
    }

    /// Catches interpolation across a step: a wave's first and last row counts are neighbors on the axis.
    #[test]
    fn the_query_axis_holds_both_sides_of_a_step() {
        let grid = DsaMqaTopkPrefillSpec::sweep_grid(&config("NVIDIA B200", 2048));
        assert_eq!(grid.axes()[0], [1.0, 1184.0, 1185.0, 2368.0, 2369.0, 3552.0, 3553.0, 4736.0, 16576.0]);
        assert!(DsaMqaTopkPrefillSpec::validate_config(&config("NVIDIA B200", 256)).is_err());
    }
}
