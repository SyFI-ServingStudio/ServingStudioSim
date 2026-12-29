//! `gemm_dgrad`: input gradient of a linear, input_grad[m, k] = output_grad[m, n] · weight[n, k] (NN layout).
//!
//! A training kernel (the linear backward of Megatron-LM / Transformer Engine). The payload fields (backend, m, n, k, dtype)
//! match the Python `GemmDgradArgs`.
//!
//! Measured apart from the forward's `single_gemm` (NT): same shapes, but cuBLAS picks a different kernel for the other layout.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GemmDgradKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Output width of the forward linear (rows of weight).
    pub n: Dim,
    /// Input width of the forward linear (columns of weight).
    pub k: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct GemmDgradKernelInput {
    /// Token count (the forward's m).
    pub m: u32,
}

pub struct GemmDgradSpec;

impl KernelSpec for GemmDgradSpec {
    type Config = GemmDgradKernelConfig;
    type Input = GemmDgradKernelInput;

    const KIND: KernelKind = "gemm_dgrad";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::token_axis()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|m| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("m", m as u32)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(GemmDgradKernel, GemmDgradSpec);


#[cfg(test)]
mod tests {
    use super::{GemmDgradKernelConfig, GemmDgradSpec};
    use crate::kernels::engine::KernelSpec;
    use crate::bridge::DType;
    use crate::Dim;

    fn config() -> GemmDgradKernelConfig {
        GemmDgradKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), n: Dim::lit(4096), k: Dim::lit(1024), dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = GemmDgradSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 67);
    }

    /// These payload fields are the contract with the Python `GemmDgradArgs`.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = GemmDgradSpec::enumerate(&config, &GemmDgradSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "m", "n", "k", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
