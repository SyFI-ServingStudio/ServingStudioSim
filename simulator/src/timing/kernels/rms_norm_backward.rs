//! `rms_norm_backward`：RMSNorm 的反向。读 output_grad[m, hidden]、forward 的 input[m, hidden]、weight[hidden] 和 forward
//! 存下的 rstd[m]（fp32），写 input_grad[m, hidden]，并把 weight_grad[hidden] 累加进 fp32（Transformer Engine 的
//! `rmsnorm_bwd`，按 token 分块归约 weight_grad）。
//!
//! 训练 kernel，Rust 侧先定契约：Python 的 `RmsNormBackwardArgs` 以后照这里的 payload 字段（backend, m, hidden, dtype）实现。
//! 形状参数与 forward 的 `rms_norm` 相同，所以 Config / sweep 照抄它。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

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
    /// token 数。
    pub m: u32,
}

pub struct RmsNormBackwardSpec;

impl KernelSpec for RmsNormBackwardSpec {
    type Config = RmsNormBackwardKernelConfig;
    type Input = RmsNormBackwardKernelInput;

    const KIND: KernelKind = "rms_norm_backward";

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
    use crate::timing::kernels::engine::KernelSpec;
    use crate::timing::bridge::DType;
    use crate::timing::Dim;

    fn config() -> RmsNormBackwardKernelConfig {
        RmsNormBackwardKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), hidden: Dim::lit(4096), dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = RmsNormBackwardSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 63);
    }

    /// 线上字段是给 Python `RmsNormBackwardArgs` 的契约。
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
