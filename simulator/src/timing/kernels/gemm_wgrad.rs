//! `gemm_wgrad`：linear 的 weight 梯度 weight_grad[n, k] (fp32) += output_grad[m, n]ᵀ · input[m, k]（TN 布局，beta = 1）。
//!
//! 训练 kernel（Megatron-LM / Transformer Engine 的 linear backward）。Rust 侧先定契约：Python 的
//! `GemmWgradArgs` 以后照这里的 payload 字段（backend, m, n, k, dtype）实现 runner。
//!
//! m（token 数）是归约维，输出大小固定；Megatron 的 gradient_accumulation_fusion 直接累加进 fp32 main_grad。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GemmWgradKernelConfig {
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
pub struct GemmWgradKernelInput {
    /// token 数（forward 的 m）。
    pub m: u32,
}

pub struct GemmWgradSpec;

impl KernelSpec for GemmWgradSpec {
    type Config = GemmWgradKernelConfig;
    type Input = GemmWgradKernelInput;

    const KIND: KernelKind = "gemm_wgrad";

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

register_kernel!(GemmWgradKernel, GemmWgradSpec);


#[cfg(test)]
mod tests {
    use super::{GemmWgradKernelConfig, GemmWgradSpec};
    use crate::timing::kernels::engine::KernelSpec;
    use crate::timing::bridge::DType;
    use crate::timing::Dim;

    fn config() -> GemmWgradKernelConfig {
        GemmWgradKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), n: Dim::lit(4096), k: Dim::lit(1024), dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = GemmWgradSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 63);
    }

    /// 线上字段是给 Python `GemmWgradArgs` 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = GemmWgradSpec::enumerate(&config, &GemmWgradSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "m", "n", "k", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
