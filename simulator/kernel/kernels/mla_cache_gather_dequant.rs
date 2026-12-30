//! `mla_cache_gather_dequant`: copies the paged fp8 latent KV into one contiguous buffer, request by request, in the activation dtype
//! (vLLM's `gather_and_maybe_dequant_cache`).
//!
//! No Python `MlaCacheGatherDequantArgs` and no row in profile.db yet: the kernel does not build until a runner fills these fields.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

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
    /// Tokens to copy: the prefix lengths summed over requests.
    pub num_tokens: u32,
}

pub struct MlaCacheGatherDequantSpec;

impl KernelSpec for MlaCacheGatherDequantSpec {
    type Config = MlaCacheGatherDequantKernelConfig;
    type Input = MlaCacheGatherDequantKernelInput;

    const KIND: KernelKind = "mla_cache_gather_dequant";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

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

    /// These payload fields are the contract with Python.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = MlaCacheGatherDequantKernelConfig { backends: vec!["placeholder"], gpu_name: "NVIDIA B200".into(), kv_lora_rank: Dim::lit(512), block_size: 64, kv_dtype: DType::Fp8E4m3, output_dtype: DType::Bf16 };
        let payloads = MlaCacheGatherDequantSpec::enumerate(&config, &MlaCacheGatherDequantSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        assert_eq!(fields, ["backend", "block_size", "kv_dtype", "kv_lora_rank", "num_tokens", "output_dtype"]);
    }
}
