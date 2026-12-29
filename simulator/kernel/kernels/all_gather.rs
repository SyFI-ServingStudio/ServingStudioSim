//! `all_gather`: each rank contributes 1/num_gpus of a buffer and every rank gets the whole buffer.
//!
//! A training collective (Megatron sequence parallelism, distributed optimizers). The payload fields (backend, num_gpus,
//! message_size_bytes, dtype, fabric) match the Python `AllGatherArgs`. Priced like `all_reduce`: by bytes, one curve measured in bf16.

use common::Fabric;
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AllGatherKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub fabric: Fabric,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct AllGatherKernelInput {
    /// Bytes of the whole (unsharded) buffer, which every rank holds after the all-gather.
    pub message_size_bytes: u64,
}

pub struct AllGatherSpec;

impl KernelSpec for AllGatherSpec {
    type Config = AllGatherKernelConfig;
    type Input = AllGatherKernelInput;

    const KIND: KernelKind = "all_gather";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 4 KB .. 4 GB (a distributed optimizer moves a whole stage's parameter / gradient bucket at once).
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

register_kernel!(AllGatherKernel, AllGatherSpec);


#[cfg(test)]
mod tests {
    use super::{AllGatherKernelConfig, AllGatherSpec};
    use crate::kernels::engine::KernelSpec;
    use common::Fabric;

    fn config() -> AllGatherKernelConfig {
        AllGatherKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), num_gpus: 8, fabric: Fabric::Nvlink }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = AllGatherSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 21);
    }

    /// These payload fields are the contract with the Python `AllGatherArgs`.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = AllGatherSpec::enumerate(&config, &AllGatherSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_gpus", "message_size_bytes", "dtype", "fabric"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
