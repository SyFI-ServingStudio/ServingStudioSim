//! `multi_tensor_l2norm`：梯度的 L2 范数（给 gradient clipping）。每个元素读一次 fp32 main_grad，输出一个标量。
//!
//! Apex / Transformer Engine 的 multi-tensor kernel：一次 launch 处理一串 tensor，成本由总元素数决定，与 tensor 怎么分无关。
//! 训练 kernel，Rust 侧先定契约：Python 的 `MultiTensorL2normArgs` 以后照这里的 payload 字段（backend, num_elements）实现。

use crate::timing::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorL2normKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorL2normKernelInput {
    /// 这一次 launch 处理的元素总数（这个 rank 持有的那份）。
    pub num_elements: u64,
}

pub struct MultiTensorL2normSpec;

impl KernelSpec for MultiTensorL2normSpec {
    type Config = MultiTensorL2normKernelConfig;
    type Input = MultiTensorL2normKernelInput;

    const KIND: KernelKind = "multi_tensor_l2norm";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 2^16 .. 2^34 个元素（一个 rank 的参数从一层的几十万到整个模型的百亿级）。
        SweepGrid::new(vec![Axis::pow2(16, 34)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(_config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_elements| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_elements", num_elements as u64)
        })
    }
}

register_kernel!(MultiTensorL2normKernel, MultiTensorL2normSpec);


#[cfg(test)]
mod tests {
    use super::{MultiTensorL2normKernelConfig, MultiTensorL2normSpec};
    use crate::timing::kernels::engine::KernelSpec;

    fn config() -> MultiTensorL2normKernelConfig {
        MultiTensorL2normKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string() }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = MultiTensorL2normSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 19);
    }

    /// 线上字段是给 Python `MultiTensorL2normArgs` 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = MultiTensorL2normSpec::enumerate(&config, &MultiTensorL2normSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_elements"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
