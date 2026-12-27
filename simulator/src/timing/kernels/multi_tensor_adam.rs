//! `multi_tensor_adam`：AdamW 一步。每个元素读 fp32 的 main_grad、master param、exp_avg、exp_avg_sq，写回后三者，并写一份 bf16 的模型 param。
//!
//! Apex / Transformer Engine 的 multi-tensor kernel：一次 launch 处理一串 tensor，成本由总元素数决定，与 tensor 怎么分无关。
//! 训练 kernel，Rust 侧先定契约：Python 的 `MultiTensorAdamArgs` 以后照这里的 payload 字段（backend, num_elements）实现。

use crate::timing::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorAdamKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorAdamKernelInput {
    /// 这一次 launch 处理的元素总数（这个 rank 持有的那份）。
    pub num_elements: u64,
}

pub struct MultiTensorAdamSpec;

impl KernelSpec for MultiTensorAdamSpec {
    type Config = MultiTensorAdamKernelConfig;
    type Input = MultiTensorAdamKernelInput;

    const KIND: KernelKind = "multi_tensor_adam";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 2^16 .. 2^33 个元素（一个 rank 的参数从一层的几十万到整个模型的几十亿）。
        // 上界 2^33：一次 launch 要 fp32 的参数、梯度、两个动量各一份（runner 只分配这四份，都是 kernel 必需的），
        // 2^34 时是 4 × 64 GiB = 256 GiB，超过 B200 的 180 GB；2^33 是 128 GiB，能放下。训练里每 rank 也到不了 2^34：
        // 那样光 fp32 的 master 参数和两个动量就要 192 GiB。GLM-5.3-Flash 训练按层各调一次（每次是一层的分片），
        // EP16 × eFSDP4 每 rank 的优化器状态全部加起来也只有 65 GiB（约 5.9e9 个元素 < 2^33）。
        // 超出网格按最后一段线性外推（这一段已是带宽受限的直线）。
        SweepGrid::new(vec![Axis::pow2(16, 33)])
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

register_kernel!(MultiTensorAdamKernel, MultiTensorAdamSpec);


#[cfg(test)]
mod tests {
    use super::{MultiTensorAdamKernelConfig, MultiTensorAdamSpec};
    use crate::timing::kernels::engine::KernelSpec;

    fn config() -> MultiTensorAdamKernelConfig {
        MultiTensorAdamKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string() }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = MultiTensorAdamSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 18);
    }

    /// 线上字段是给 Python `MultiTensorAdamArgs` 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = MultiTensorAdamSpec::enumerate(&config, &MultiTensorAdamSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_elements"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
