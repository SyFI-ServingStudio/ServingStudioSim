//! `mla_cache_gather_dequant`：把散在各页的 fp8 latent KV 按请求拷成连续的一份，同时还原成激活的 dtype（vLLM 的 `gather_and_maybe_dequant_cache`）。
//!
//! Rust 侧先定契约：profile.db 还没有它的行，Python 的 `MlaCacheGatherDequantArgs` 以后照这里的 payload 字段实现。没有行时建 kernel 会报错。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MlaCacheGatherDequantKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub kv_lora_rank: Dim,
    pub block_size: u32,
    #[kv_dtype]
    pub kv_dtype: DType,
    #[compute_dtype]
    pub output_dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MlaCacheGatherDequantKernelInput {
    /// 拷多少个 token：各请求前文长度之和。
    pub num_tokens: u32,
}

pub struct MlaCacheGatherDequantSpec;

impl KernelSpec for MlaCacheGatherDequantSpec {
    type Config = MlaCacheGatherDequantKernelConfig;
    type Input = MlaCacheGatherDequantKernelInput;

    const KIND: KernelKind = "mla_cache_gather_dequant";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("kv_lora_rank", config.kv_lora_rank.get())
                .with("block_size", config.block_size)
                .with("kv_dtype", config.kv_dtype.as_str())
                .with("output_dtype", config.output_dtype.as_str())
        })
    }
}

register_kernel!(MlaCacheGatherDequantKernel, MlaCacheGatherDequantSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// 线上字段是给 Python 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = MlaCacheGatherDequantKernelConfig { backends: vec!["placeholder"], gpu_name: "NVIDIA B200".into(), kv_lora_rank: Dim::lit(512), block_size: 64, kv_dtype: DType::Fp8E4m3, output_dtype: DType::Bf16 };
        let payloads = MlaCacheGatherDequantSpec::enumerate(&config, &MlaCacheGatherDequantSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        assert_eq!(fields, ["backend", "block_size", "kv_dtype", "kv_lora_rank", "num_tokens", "output_dtype"]);
    }
}
