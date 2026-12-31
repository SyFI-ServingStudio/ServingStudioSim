//! Stages the inputs of a fused NVFP4 MoE launch: each row is scaled by its own
//! maximum and quantized to NVFP4, its top-k ids and weights are copied to the launch
//! buffers, the local experts' scales are written and, for a fused MXFP8 shared
//! expert, an MXFP8 copy of the row.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeNvfp4InputStagingKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    /// Experts per row.
    pub top_k: u32,
    /// Experts on this GPU, whose scales are written.
    pub num_local_experts: u32,
    /// Input format of the fused shared expert; `None` when the launch has none.
    pub shared_dtype: Option<DType>,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MoeNvfp4InputStagingKernelInput {
    /// Rows this rank enters the MoE launch with, padding included.
    pub num_tokens: u32,
}

pub struct MoeNvfp4InputStagingSpec;

/// 2^32 values. On B200, 524,288 rows of 6,144 (3.2e9 values) run and 1,048,576
/// rows (6.4e9) read an illegal address.
const MAX_HIDDEN_VALUES: f64 = 4_294_967_296.0;

impl KernelSpec for MoeNvfp4InputStagingSpec {
    type Config = MoeNvfp4InputStagingKernelConfig;
    type Input = MoeNvfp4InputStagingKernelInput;

    const KIND: KernelKind = "moe_nvfp4_input_staging";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // vLLM `prepare_megamoe.py`: hidden_size % 128 == 0.
        let hidden = config.hidden_size.get();
        anyhow::ensure!(hidden > 0 && hidden % 128 == 0, "moe_nvfp4_input_staging needs a hidden_size in multiples of 128, got {hidden}");
        anyhow::ensure!(config.top_k > 0 && config.num_local_experts > 0, "moe_nvfp4_input_staging needs a positive top_k and num_local_experts");
        anyhow::ensure!(
            matches!(config.shared_dtype, None | Some(DType::Mxfp8E4m3)),
            "moe_nvfp4_input_staging stages an mxfp8_e4m3 shared input or none, not {:?}",
            config.shared_dtype
        );
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// The launch faults on a hidden tensor of more than [`MAX_HIDDEN_VALUES`].
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand(|cell| cell[0] * f64::from(config.hidden_size.get()) > MAX_HIDDEN_VALUES)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("hidden_size", config.hidden_size.get())
                .with("top_k", config.top_k)
                .with("num_local_experts", config.num_local_experts)
                .with("shared_dtype", config.shared_dtype.map_or("none", DType::as_str))
        })
    }
}

register_kernel!(MoeNvfp4InputStagingKernel, MoeNvfp4InputStagingSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(hidden_size: u32, shared_dtype: Option<DType>) -> MoeNvfp4InputStagingKernelConfig {
        MoeNvfp4InputStagingKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".into(),
            hidden_size: hidden_size.into(),
            top_k: 8,
            num_local_experts: 32,
            shared_dtype,
        }
    }

    /// Catches a payload that differs from the Python args, `none` for no shared expert included.
    #[test]
    fn payload_matches_the_python_args() {
        for (shared_dtype, wire) in [(Some(DType::Mxfp8E4m3), "mxfp8_e4m3"), (None, "none")] {
            let rows = MoeNvfp4InputStagingSpec::enumerate(&config(6144, shared_dtype), &SweepGrid::new(vec![Axis::values([64])]), "vllm_triton");
            assert_eq!(
                serde_json::to_value(rows[0].fields()).unwrap(),
                serde_json::json!({"backend": "vllm_triton", "num_tokens": 64, "hidden_size": 6144, "top_k": 8, "num_local_experts": 32, "shared_dtype": wire})
            );
        }
    }

    /// Catches a grid that measures the row count the launch faults on.
    #[test]
    fn the_grid_stops_before_the_launch_faults() {
        let config = config(6144, None);
        let grid = MoeNvfp4InputStagingSpec::sweep_grid(&config);
        let mask = MoeNvfp4InputStagingSpec::infeasible_mask(&config, &grid);
        let masked: Vec<f64> = grid.axes()[0].iter().zip(&mask).filter(|(_, masked)| **masked).map(|(rows, _)| *rows).collect();
        assert_eq!(masked, [1_048_576.0]);
    }

    #[test]
    fn inputs_the_launch_does_not_stage_are_errors() {
        let valid = |hidden, shared| MoeNvfp4InputStagingSpec::validate_config(&config(hidden, shared)).is_ok();
        assert!(valid(6144, Some(DType::Mxfp8E4m3)) && valid(6144, None));
        assert!(!valid(6100, None) && !valid(6144, Some(DType::Bf16)));
    }
}
