//! `rms_norm_backward`: RMSNorm backward. Reads output_grad[m, hidden], the forward's input[m, hidden], weight[hidden] and
//! saved rstd[m] (fp32); writes input_grad[m, hidden] and accumulates weight_grad[hidden] in fp32 (Transformer Engine's
//! `rmsnorm_bwd`, which reduces weight_grad over blocks of tokens).
//!
//! The payload fields (backend, m, hidden, dtype) match the Python `RmsNormBackwardArgs`. The shape parameters are those of
//! the forward's `rms_norm`, so the Config and sweep are the same.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RmsNormBackwardKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct RmsNormBackwardKernelInput {
    /// Token count.
    pub m: u32,
}

pub struct RmsNormBackwardSpec;

impl KernelSpec for RmsNormBackwardSpec {
    type Config = RmsNormBackwardKernelConfig;
    type Input = RmsNormBackwardKernelInput;

    const KIND: KernelKind = "rms_norm_backward";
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
                .with("hidden", config.hidden.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(RmsNormBackwardKernel, RmsNormBackwardSpec);


#[cfg(test)]
mod tests {
    use super::{RmsNormBackwardKernelConfig, RmsNormBackwardSpec};
    use crate::kernels::engine::KernelSpec;
    use crate::bridge::DType;
    use crate::Dim;

    fn config() -> RmsNormBackwardKernelConfig {
        RmsNormBackwardKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), hidden: Dim::lit(4096), dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = RmsNormBackwardSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 63);
    }

    /// These payload fields are the contract with the Python `RmsNormBackwardArgs`.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = RmsNormBackwardSpec::enumerate(&config, &RmsNormBackwardSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "m", "hidden", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
