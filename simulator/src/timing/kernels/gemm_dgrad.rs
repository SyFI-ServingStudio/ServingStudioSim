//! `gemm_dgrad`：linear 的输入梯度 input_grad[m, k] = output_grad[m, n] · weight[n, k]（NN 布局）。
//!
//! 训练 kernel（Megatron-LM / Transformer Engine 的 linear backward）。Rust 侧先定契约：Python 的
//! `GemmDgradArgs` 以后照这里的 payload 字段（backend, m, n, k, dtype）实现 runner。
//!
//! 与 forward 的 `single_gemm`（NT）形状相同、布局不同，cuBLAS 选的 kernel 不同，所以单独测。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GemmDgradKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// forward linear 的输出宽度（weight 的行数）。
    pub n: Dim,
    /// forward linear 的输入宽度（weight 的列数）。
    pub k: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct GemmDgradKernelInput {
    /// token 数（forward 的 m）。
    pub m: u32,
}

pub struct GemmDgradSpec;

impl KernelSpec for GemmDgradSpec {
    type Config = GemmDgradKernelConfig;
    type Input = GemmDgradKernelInput;

    const KIND: KernelKind = "gemm_dgrad";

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
    use crate::timing::kernels::engine::KernelSpec;
    use crate::timing::bridge::DType;
    use crate::timing::Dim;

    fn config() -> GemmDgradKernelConfig {
        GemmDgradKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), n: Dim::lit(4096), k: Dim::lit(1024), dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = GemmDgradSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 63);
    }

    /// 线上字段是给 Python `GemmDgradArgs` 的契约。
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
