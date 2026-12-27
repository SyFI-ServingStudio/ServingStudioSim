//! `reduce_scatter`：每个 rank 给出完整缓冲，求和后每个 rank 得到 1/num_gpus。
//!
//! 训练用的集合通信（Megatron 的 sequence parallel、分布式 optimizer）。Rust 侧先定契约：Python runner 以后照
//! payload 字段（backend, num_gpus, message_size_bytes, dtype, fabric）实现，计价方式同 `all_reduce`：按字节、bf16 测一条曲线。

use crate::common::Fabric;
use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ReduceScatterKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub fabric: Fabric,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct ReduceScatterKernelInput {
    /// 完整（未切分）缓冲的字节数：reduce-scatter 之前每个 rank 交出的整个缓冲。
    pub message_size_bytes: u64,
}

pub struct ReduceScatterSpec;

impl KernelSpec for ReduceScatterSpec {
    type Config = ReduceScatterKernelConfig;
    type Input = ReduceScatterKernelInput;

    const KIND: KernelKind = "reduce_scatter";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 4 KB .. 4 GB（分布式 optimizer 一次搬整个 stage 的参数 / 梯度桶）。
        SweepGrid::new(vec![Axis::pow2(12, 32)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|message_size| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("message_size_bytes", message_size as u64)
                .with("dtype", DType::Bf16.as_str())
                .with("fabric", config.fabric.as_str())
        })
    }
}

register_kernel!(ReduceScatterKernel, ReduceScatterSpec);


#[cfg(test)]
mod tests {
    use super::{ReduceScatterKernelConfig, ReduceScatterSpec};
    use crate::timing::kernels::engine::KernelSpec;
    use crate::common::Fabric;

    fn config() -> ReduceScatterKernelConfig {
        ReduceScatterKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), num_gpus: 8, fabric: Fabric::Nvlink }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = ReduceScatterSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 21);
    }

    /// 线上字段是给 Python `ReduceScatterArgs` 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = ReduceScatterSpec::enumerate(&config, &ReduceScatterSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_gpus", "message_size_bytes", "dtype", "fabric"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
